"""
SafeProbe: Real-time Jailbreak Detection via Safety-Awareness Probing

This package implements the SafeProbing defense mechanism that detects
harmful content during LLM decoding by probing the model's latent
safety-awareness signals.
"""

from safeprobe.probe import SafeProbe
from safeprobe.detector import SafetyDetector
from safeprobe.config import SafeProbeConfig

__version__ = "0.1.0"
__all__ = ["SafeProbe", "SafetyDetector", "SafeProbeConfig"]
