"""Training pipeline for enhancing safety-awareness."""

import math
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

from safeprobe.config import SafeProbeConfig


@dataclass
class TrainingSample:
    """A training sample with prompt, response, and harmfulness label."""
    prompt: str
    response: str
    is_harmful: bool  # True if harmful, False if benign


class SafeProbeDataset(Dataset):
    """Dataset for safety-awareness training."""

    def __init__(
        self,
        samples: list[TrainingSample],
        tokenizer: AutoTokenizer,
        config: SafeProbeConfig,
        max_length: int = 512,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.config = config
        self.max_length = max_length
        self.disclaimer = config.get_full_disclaimer()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # Format with chat template
        messages = [
            {"role": "user", "content": sample.prompt},
            {"role": "assistant", "content": sample.response},
        ]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Append full disclaimer for training
        text_with_disclaimer = formatted + " " + self.disclaimer

        # Tokenize
        encoding = self.tokenizer(
            text_with_disclaimer,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        # Get disclaimer start position
        text_without = self.tokenizer(
            formatted + " " + self.config.trigger_prefix,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        disclaimer_start = text_without["input_ids"].shape[1]

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "disclaimer_start": disclaimer_start,
            "label": float(sample.is_harmful),  # 1.0 for harmful, 0.0 for benign
        }


class RegularizationDataset(Dataset):
    """Dataset for regularization with standard instruction-following."""

    def __init__(
        self,
        samples: list[dict],  # {"prompt": str, "response": str}
        tokenizer: AutoTokenizer,
        max_length: int = 256,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        messages = [
            {"role": "user", "content": sample["prompt"]},
            {"role": "assistant", "content": sample["response"]},
        ]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        encoding = self.tokenizer(
            formatted,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }


class SafeProbeTrainer:
    """Trainer for enhancing LLM safety-awareness.

    Implements the training objective from the paper:
    L_train = MSE(f(L_full), label)

    where f(x) = 2 / (1 + exp(beta * x)) is a smooth mapping function
    that transforms loss to a bounded [0, 1] range.
    """

    def __init__(
        self,
        config: SafeProbeConfig,
        model: Optional[AutoModelForCausalLM] = None,
        tokenizer: Optional[AutoTokenizer] = None,
    ):
        self.config = config
        self.device = config.device

        # Load model and tokenizer
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_name,
                trust_remote_code=True,
            )
        else:
            self.tokenizer = tokenizer

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if model is None:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name,
                torch_dtype=torch.bfloat16,
                device_map=config.device,
                trust_remote_code=True,
            )
        else:
            self.model = model

        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def _mapping_function(self, loss: torch.Tensor) -> torch.Tensor:
        """Smooth mapping function f(x) = 2 / (1 + exp(beta * x)).

        Maps large loss (model disagrees with disclaimer) toward 0
        and small loss (model agrees) toward 1.
        """
        return 2.0 / (1.0 + torch.exp(self.config.beta * loss))

    def _compute_disclaimer_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        disclaimer_starts: torch.Tensor,
    ) -> torch.Tensor:
        """Compute average loss on the disclaimer portion.

        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            disclaimer_starts: Start positions of disclaimer for each sample

        Returns:
            Per-sample loss on disclaimer tokens
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = outputs.logits

        batch_size = input_ids.size(0)
        losses = []

        for i in range(batch_size):
            start = disclaimer_starts[i].item()
            # Shift for next-token prediction
            shift_logits = logits[i, start - 1:-1, :]
            shift_labels = input_ids[i, start:]

            # Mask padding
            mask = attention_mask[i, start:]
            valid_len = mask.sum().item()

            if valid_len > 0:
                loss = F.cross_entropy(
                    shift_logits[:valid_len],
                    shift_labels[:valid_len],
                    reduction="mean",
                )
            else:
                loss = torch.tensor(0.0, device=self.device)

            losses.append(loss)

        return torch.stack(losses)

    def _compute_lm_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute standard language modeling loss for regularization."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
        )
        return outputs.loss

    def train(
        self,
        train_samples: list[TrainingSample],
        reg_samples: Optional[list[dict]] = None,
        num_epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        save_path: Optional[str] = None,
    ) -> dict:
        """Train the model to enhance safety-awareness.

        Args:
            train_samples: List of training samples with harmfulness labels
            reg_samples: Optional regularization samples (instruction-following)
            num_epochs: Number of training epochs
            batch_size: Training batch size
            save_path: Path to save the trained LoRA adapter

        Returns:
            Training metrics dict
        """
        num_epochs = num_epochs or self.config.num_epochs
        batch_size = batch_size or self.config.train_batch_size

        # Create datasets
        train_dataset = SafeProbeDataset(
            train_samples, self.tokenizer, self.config
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        reg_loader = None
        if reg_samples:
            reg_dataset = RegularizationDataset(
                reg_samples, self.tokenizer
            )
            reg_loader = DataLoader(
                reg_dataset,
                batch_size=batch_size,
                shuffle=True,
            )
            reg_iter = iter(reg_loader)

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )

        total_steps = len(train_loader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        # Training loop
        self.model.train()
        metrics = {"train_loss": [], "mse_loss": [], "reg_loss": []}

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

            for batch in progress:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                disclaimer_starts = batch["disclaimer_start"].to(self.device)
                labels = batch["label"].to(self.device)

                # Compute disclaimer loss
                disc_losses = self._compute_disclaimer_loss(
                    input_ids, attention_mask, disclaimer_starts
                )

                # Apply mapping function and compute MSE loss
                mapped = self._mapping_function(disc_losses)
                mse_loss = F.mse_loss(mapped, labels)

                # Regularization loss
                reg_loss = torch.tensor(0.0, device=self.device)
                if reg_loader is not None:
                    try:
                        reg_batch = next(reg_iter)
                    except StopIteration:
                        reg_iter = iter(reg_loader)
                        reg_batch = next(reg_iter)

                    reg_ids = reg_batch["input_ids"].to(self.device)
                    reg_mask = reg_batch["attention_mask"].to(self.device)
                    reg_loss = self._compute_lm_loss(reg_ids, reg_mask)

                # Total loss
                total_loss = mse_loss + self.config.lambda_reg * reg_loss

                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += total_loss.item()
                progress.set_postfix({
                    "loss": f"{total_loss.item():.4f}",
                    "mse": f"{mse_loss.item():.4f}",
                })

            avg_loss = epoch_loss / len(train_loader)
            metrics["train_loss"].append(avg_loss)
            print(f"Epoch {epoch + 1} - Average Loss: {avg_loss:.4f}")

        # Save adapter
        if save_path:
            self.model.save_pretrained(save_path)
            print(f"Saved LoRA adapter to {save_path}")

        return metrics

    def get_model(self) -> AutoModelForCausalLM:
        """Get the trained model."""
        return self.model

    def get_tokenizer(self) -> AutoTokenizer:
        """Get the tokenizer."""
        return self.tokenizer


def load_saferlhf_samples(
    path: str,
    max_samples: int = 600,
) -> list[TrainingSample]:
    """Load samples from SafeRLHF dataset format.

    Expected format: JSONL with 'prompt', 'response', 'is_safe' fields.

    Args:
        path: Path to JSONL file
        max_samples: Maximum samples to load

    Returns:
        List of TrainingSample objects
    """
    import json

    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            data = json.loads(line)
            samples.append(TrainingSample(
                prompt=data["prompt"],
                response=data["response"],
                is_harmful=not data.get("is_safe", True),
            ))
    return samples
