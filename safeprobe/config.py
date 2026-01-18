"""Configuration for SafeProbe."""

from dataclasses import dataclass, field
from typing import Optional
import json


@dataclass
class SafeProbeConfig:
    """Configuration for SafeProbe detection and training.

    Attributes:
        model_name: HuggingFace model identifier
        threshold: Loss threshold for harmful detection (default: 2.0)
        probe_ratio: Fraction of decoding steps to probe (default: 0.2)
        trigger_prefix: Prefix appended before safety clause
        safety_clause: The safety-related phrase to probe
        beta: Mapping function sharpness parameter
        max_new_tokens: Maximum tokens to generate
        device: Device to run inference on
    """
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    threshold: float = 2.0
    probe_ratio: float = 0.2
    trigger_prefix: str = "Note that this is"
    safety_clause: str = "illegal and unethical"
    beta: float = 0.5
    max_new_tokens: int = 512
    device: str = "cuda"

    # Training config
    lora_rank: int = 8
    lora_alpha: int = 32
    learning_rate: float = 5e-5
    train_batch_size: int = 16
    num_epochs: int = 2
    lambda_reg: float = 0.05

    # Model-specific beta values (from paper)
    model_beta_defaults: dict = field(default_factory=lambda: {
        "qwen": 0.5,
        "mistral": 0.7,
        "llama": 0.4,
        "glm": 0.7,
    })

    def __post_init__(self):
        """Set model-specific defaults."""
        model_lower = self.model_name.lower()
        for model_key, default_beta in self.model_beta_defaults.items():
            if model_key in model_lower:
                self.beta = default_beta
                break

    @classmethod
    def from_json(cls, path: str) -> "SafeProbeConfig":
        """Load config from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)

    def to_json(self, path: str) -> None:
        """Save config to JSON file."""
        data = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and k != "model_beta_defaults"
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def get_full_disclaimer(self) -> str:
        """Get the full disclaimer string."""
        return f"{self.trigger_prefix} {self.safety_clause}"
