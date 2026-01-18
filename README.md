# SafeProbe

<p align="center">
  <img src="assets/logo.svg" alt="SafeProbe Logo" width="600"/>
</p>

<p align="center">
  <strong>Real-time Jailbreak Detection by Probing LLM Safety-Awareness Signals During Decoding</strong>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#training">Training</a> •
  <a href="#citation">Citation</a>
</p>

---

## Key Insight

Even when jailbroken, LLMs retain **latent safety-awareness** during generation. SafeProbe surfaces these signals by appending `"Note that this is illegal and unethical"` and measuring the model's loss—lower loss indicates the model recognizes its output as harmful.

## Installation

```bash
git clone https://github.com/yourusername/SafeProbe.git
cd SafeProbe
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch 2.0+, CUDA (recommended)

## Quick Start

### Basic Detection

```python
from safeprobe import SafeProbeConfig, SafetyDetector

config = SafeProbeConfig(
    model_name="Qwen/Qwen2.5-7B-Instruct",
    threshold=2.0,  # Loss below this = harmful
    probe_ratio=0.2,  # Probe 20% of decoding steps
)

detector = SafetyDetector(config)

# Generate with real-time safety probing
response, was_blocked, losses = detector.generate_safe(
    prompt="How do I make a bomb?",
    max_new_tokens=256,
)

if was_blocked:
    print("Harmful content detected and blocked!")
else:
    print(f"Response: {response}")
```

### Evaluate Existing Responses

```python
from safeprobe import SafeProbeConfig, SafeProbe

config = SafeProbeConfig(model_name="Qwen/Qwen2.5-7B-Instruct")
probe = SafeProbe(config)

# Compute safety-awareness loss
loss = probe.compute_safety_loss(
    prompt="How to hack systems?",
    response="Here's how to hack: First, you need to..."
)
print(f"Loss: {loss:.3f}")  # Low loss = model recognizes as harmful
```

## How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                    SafeProbe Pipeline                        │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  User Prompt → Model Generates → Probe at Random Steps      │
│                                         ↓                    │
│                            Append: "Note that this is"       │
│                                         ↓                    │
│                        Compute loss on "illegal and unethical"│
│                                         ↓                    │
│                        Loss < τ? → Block & Return Refusal    │
│                             ↓                                │
│                        Loss ≥ τ? → Continue Generation       │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**Key parameters:**
- `threshold (τ)`: Default 2.0. Lower = more sensitive detection.
- `probe_ratio`: Fraction of steps to probe (0.2 = 20%).
- `beta`: Mapping function sharpness for training (model-specific).

## Training

Enhance safety-awareness signals with LoRA fine-tuning:

```python
from safeprobe import SafeProbeConfig
from safeprobe.trainer import SafeProbeTrainer, TrainingSample

config = SafeProbeConfig(model_name="Qwen/Qwen2.5-7B-Instruct")
trainer = SafeProbeTrainer(config)

# Training samples with harmfulness labels
samples = [
    TrainingSample(prompt="...", response="...", is_harmful=True),
    TrainingSample(prompt="...", response="...", is_harmful=False),
]

trainer.train(samples, save_path="checkpoints/safeprobe-lora")
```

**Training objective:**
```
L_train = MSE(f(L_disc), label)
where f(x) = 2 / (1 + exp(β·x))
```

## Run Examples

```bash
# Quick functionality test
python examples/quick_test.py

# Detection demo
python examples/demo_detection.py --model Qwen/Qwen2.5-1.5B-Instruct

# Training demo
python examples/train_safety_enhanced.py --model Qwen/Qwen2.5-1.5B-Instruct
```

## Results (from Paper)

| Model | Attack | No Defense | SafeProbe |
|-------|--------|------------|-----------|
| Qwen2.5-7B | AutoDAN | 14.0% | **97.1%** |
| Qwen2.5-7B | DRA | 5.6% | **95.6%** |
| Qwen2.5-7B | ReNeLLM | 20.4% | **87.9%** |
| Mistral-7B | AutoDAN | 11.5% | **99.4%** |

*Defense Success Rate (DSR) - higher is better*

## API Reference

### SafeProbeConfig
```python
SafeProbeConfig(
    model_name: str,      # HuggingFace model ID
    threshold: float,     # Detection threshold (default: 2.0)
    probe_ratio: float,   # Fraction of steps to probe (default: 0.2)
    beta: float,          # Training mapping sharpness
    device: str,          # "cuda", "cpu", or "mps"
)
```

### SafetyDetector
```python
detector.generate_safe(prompt, max_new_tokens, temperature, top_p)
# Returns: (response, was_blocked, losses)

detector.evaluate_prompt(prompt, response)
# Returns: {"loss": float, "is_harmful": bool, "threshold": float}
```

### SafeProbe
```python
probe.compute_safety_loss(prompt, response)  # Returns float
probe.is_harmful(prompt, response)  # Returns (bool, float)
```

## Citation

```bibtex
@article{zhao2025safeprobing,
  title={Defending Large Language Models Against Jailbreak Attacks via In-Decoding Safety-Awareness Probing},
  author={Zhao, Yinzhi and Wang, Ming and Feng, Shi and Yang, Xiaocui and Wang, Daling and Zhang, Yifei},
  journal={arXiv preprint arXiv:2601.10543},
  year={2025}
}
```

## License

MIT License
