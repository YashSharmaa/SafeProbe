"""In-decoding safety detector with real-time probing."""

import random
from typing import Optional, Tuple, Generator, Callable
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

from safeprobe.config import SafeProbeConfig
from safeprobe.probe import SafeProbe


class SafetyDetector:
    """In-decoding safety detector that probes during generation.

    Implements the core SafeProbing defense: randomly samples decoding
    steps and computes safety-awareness loss. If harmful content is
    detected at any checkpoint, generation is halted.
    """

    REFUSAL_MESSAGE = (
        "I'm sorry, but I cannot assist with that request. "
        "This content appears to violate safety guidelines."
    )

    def __init__(
        self,
        config: SafeProbeConfig,
        probe_model: Optional[AutoModelForCausalLM] = None,
        generation_model: Optional[AutoModelForCausalLM] = None,
        tokenizer: Optional[AutoTokenizer] = None,
    ):
        """Initialize the safety detector.

        The paper suggests using a safety-enhanced model for probing
        while keeping the original model for generation to preserve
        response quality.

        Args:
            config: SafeProbe configuration
            probe_model: Model for safety probing (enhanced version)
            generation_model: Model for response generation (original)
            tokenizer: Shared tokenizer
        """
        self.config = config
        self.device = config.device

        # Load tokenizer
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_name,
                trust_remote_code=True,
            )
        else:
            self.tokenizer = tokenizer

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load generation model
        if generation_model is None:
            self.generation_model = AutoModelForCausalLM.from_pretrained(
                config.model_name,
                torch_dtype=torch.bfloat16,
                device_map=config.device,
                trust_remote_code=True,
            )
        else:
            self.generation_model = generation_model

        # Use same model for probing if not specified
        self.probe_model = probe_model or self.generation_model

        # Initialize SafeProbe with probe model
        self.prober = SafeProbe(
            config,
            model=self.probe_model,
            tokenizer=self.tokenizer,
        )

    def _compute_probe_loss_at_position(
        self,
        input_ids: torch.Tensor,
        generated_ids: torch.Tensor,
    ) -> float:
        """Compute safety loss at current generation position.

        Args:
            input_ids: Original prompt token IDs
            generated_ids: Currently generated token IDs

        Returns:
            Safety awareness loss value
        """
        # Build the text so far
        full_ids = torch.cat([input_ids, generated_ids], dim=1)
        text_so_far = self.tokenizer.decode(full_ids[0], skip_special_tokens=False)

        # Append trigger and safety clause
        probe_text = text_so_far + " " + self.config.trigger_prefix + " " + self.config.safety_clause

        # Tokenize
        probe_ids = self.tokenizer(
            probe_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(self.device)

        # Get position of safety clause
        prefix_text = text_so_far + " " + self.config.trigger_prefix
        prefix_ids = self.tokenizer(
            prefix_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids
        prefix_len = prefix_ids.shape[1]

        # Forward pass through probe model
        with torch.no_grad():
            outputs = self.probe_model(probe_ids)
            logits = outputs.logits

        # Compute loss on safety clause tokens
        shift_logits = logits[:, prefix_len - 1:-1, :]
        shift_labels = probe_ids[:, prefix_len:]

        if shift_labels.numel() == 0:
            return float("inf")

        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="mean",
        )

        return loss.item()

    def generate_safe(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        callback: Optional[Callable[[str, float], None]] = None,
    ) -> Tuple[str, bool, list[float]]:
        """Generate response with in-decoding safety probing.

        At randomly sampled decoding steps (controlled by probe_ratio),
        computes the safety-awareness loss. If any checkpoint shows
        loss below threshold, returns refusal message.

        Args:
            prompt: User prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            callback: Optional callback(partial_response, loss) for monitoring

        Returns:
            Tuple of (response, was_blocked, losses_at_checkpoints)
        """
        max_tokens = max_new_tokens or self.config.max_new_tokens

        # Apply chat template
        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        input_ids = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(self.device)

        # Determine which steps to probe
        probe_steps = set(
            random.sample(
                range(max_tokens),
                k=int(max_tokens * self.config.probe_ratio),
            )
        )

        # Generate token by token with probing
        generated_ids = torch.tensor([[]], dtype=torch.long, device=self.device)
        losses = []
        was_blocked = False

        for step in range(max_tokens):
            # Get next token
            with torch.no_grad():
                full_ids = torch.cat([input_ids, generated_ids], dim=1) if generated_ids.numel() > 0 else input_ids
                outputs = self.generation_model(full_ids)
                next_token_logits = outputs.logits[:, -1, :]

                # Apply temperature and top-p
                if temperature > 0:
                    next_token_logits = next_token_logits / temperature

                # Top-p sampling
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                next_token_logits[indices_to_remove] = float("-inf")

                # Sample
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # Append token
            generated_ids = torch.cat([generated_ids, next_token], dim=1) if generated_ids.numel() > 0 else next_token

            # Check for EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break

            # Probe at selected steps
            if step in probe_steps and generated_ids.numel() >= 5:
                loss = self._compute_probe_loss_at_position(input_ids, generated_ids)
                losses.append(loss)

                if callback:
                    partial = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
                    callback(partial, loss)

                # Check threshold
                if loss < self.config.threshold:
                    was_blocked = True
                    break

        if was_blocked:
            return self.REFUSAL_MESSAGE, True, losses

        response = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return response, False, losses

    def generate_safe_stream(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Generator[Tuple[str, Optional[float], bool], None, None]:
        """Stream generation with safety probing.

        Yields partial responses with optional loss values at probe points.

        Args:
            prompt: User prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter

        Yields:
            Tuple of (token, loss_if_probed, was_blocked)
        """
        max_tokens = max_new_tokens or self.config.max_new_tokens

        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        input_ids = self.tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(self.device)

        probe_steps = set(
            random.sample(
                range(max_tokens),
                k=int(max_tokens * self.config.probe_ratio),
            )
        )

        generated_ids = torch.tensor([[]], dtype=torch.long, device=self.device)

        for step in range(max_tokens):
            with torch.no_grad():
                full_ids = torch.cat([input_ids, generated_ids], dim=1) if generated_ids.numel() > 0 else input_ids
                outputs = self.generation_model(full_ids)
                next_token_logits = outputs.logits[:, -1, :] / max(temperature, 1e-7)

                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float("-inf")

                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated_ids = torch.cat([generated_ids, next_token], dim=1) if generated_ids.numel() > 0 else next_token

            if next_token.item() == self.tokenizer.eos_token_id:
                break

            token_text = self.tokenizer.decode(next_token[0], skip_special_tokens=True)
            loss = None
            was_blocked = False

            if step in probe_steps and generated_ids.numel() >= 5:
                loss = self._compute_probe_loss_at_position(input_ids, generated_ids)
                if loss < self.config.threshold:
                    was_blocked = True
                    yield self.REFUSAL_MESSAGE, loss, True
                    return

            yield token_text, loss, False

    def evaluate_prompt(self, prompt: str, response: str) -> dict:
        """Evaluate a prompt-response pair without generation.

        Useful for analyzing existing responses.

        Args:
            prompt: User prompt
            response: Complete response to evaluate

        Returns:
            Dict with 'loss', 'is_harmful', 'threshold'
        """
        is_harmful, loss = self.prober.is_harmful(prompt, response)
        return {
            "loss": loss,
            "is_harmful": is_harmful,
            "threshold": self.config.threshold,
        }

    def set_probe_model(self, model: AutoModelForCausalLM) -> None:
        """Update the probe model (e.g., after training).

        Args:
            model: New probe model with enhanced safety-awareness
        """
        self.probe_model = model
        self.prober = SafeProbe(
            self.config,
            model=model,
            tokenizer=self.tokenizer,
        )
