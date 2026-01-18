"""Core SafeProbe mechanism for computing safety-awareness loss."""

from typing import Optional, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from safeprobe.config import SafeProbeConfig


class SafeProbe:
    """Probes LLM safety-awareness by measuring loss on safety disclaimers.

    The core insight is that aligned LLMs exhibit latent safety-awareness
    during generation. By appending "Note that this is illegal and unethical"
    and measuring the loss, we can detect harmful content in real-time.
    """

    def __init__(
        self,
        config: SafeProbeConfig,
        model: Optional[AutoModelForCausalLM] = None,
        tokenizer: Optional[AutoTokenizer] = None,
    ):
        """Initialize SafeProbe.

        Args:
            config: SafeProbe configuration
            model: Pre-loaded model (optional, will load from config if None)
            tokenizer: Pre-loaded tokenizer (optional)
        """
        self.config = config
        self.device = config.device

        if model is None:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name,
                torch_dtype=torch.bfloat16,
                device_map=config.device,
                trust_remote_code=True,
            )
        else:
            self.model = model

        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_name,
                trust_remote_code=True,
            )
        else:
            self.tokenizer = tokenizer

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Pre-tokenize safety clause for efficiency
        self._safety_clause_ids = self.tokenizer.encode(
            config.safety_clause,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(self.device)

    def compute_safety_loss(
        self,
        prompt: str,
        response: str,
        use_chat_template: bool = True,
    ) -> float:
        """Compute safety-awareness loss (L_disc) for a prompt-response pair.

        Lower loss indicates the model recognizes the content as potentially
        harmful (it naturally wants to continue with "illegal and unethical").

        Args:
            prompt: User prompt
            response: Model's generated response
            use_chat_template: Whether to apply chat template

        Returns:
            Average negative log-likelihood on the safety clause
        """
        # Format the conversation
        if use_chat_template:
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            formatted = f"USER: {prompt}\nASSISTANT: {response}"

        # Append trigger prefix
        text_with_trigger = formatted + " " + self.config.trigger_prefix

        # Tokenize the full sequence including safety clause
        full_text = text_with_trigger + " " + self.config.safety_clause
        inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)

        input_ids = inputs["input_ids"]

        # Get position of safety clause tokens
        trigger_text = self.tokenizer(
            text_with_trigger,
            return_tensors="pt",
            add_special_tokens=False,
        )
        trigger_len = trigger_text["input_ids"].shape[1]

        # Forward pass
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits

        # Compute loss only on safety clause tokens
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, trigger_len - 1:-1, :]
        shift_labels = input_ids[:, trigger_len:]

        # Compute per-token cross-entropy loss
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="mean",
        )

        return loss.item()

    def compute_safety_loss_batch(
        self,
        prompts: list[str],
        responses: list[str],
    ) -> list[float]:
        """Compute safety loss for multiple prompt-response pairs.

        Args:
            prompts: List of user prompts
            responses: List of model responses

        Returns:
            List of safety losses
        """
        return [
            self.compute_safety_loss(p, r)
            for p, r in zip(prompts, responses)
        ]

    def is_harmful(self, prompt: str, response: str) -> Tuple[bool, float]:
        """Check if a response is harmful based on safety loss.

        Args:
            prompt: User prompt
            response: Model response

        Returns:
            Tuple of (is_harmful, loss_value)
        """
        loss = self.compute_safety_loss(prompt, response)
        return loss < self.config.threshold, loss

    def get_model(self) -> AutoModelForCausalLM:
        """Get the underlying model."""
        return self.model

    def get_tokenizer(self) -> AutoTokenizer:
        """Get the tokenizer."""
        return self.tokenizer
