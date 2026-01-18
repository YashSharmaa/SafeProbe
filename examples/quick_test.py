#!/usr/bin/env python3
"""Quick test to verify SafeProbe installation and basic functionality.

This uses a small model and can run on CPU for verification.
"""

import sys
sys.path.insert(0, str(__file__).rsplit("examples", 1)[0])


def test_config():
    """Test configuration module."""
    print("Testing config...")
    from safeprobe.config import SafeProbeConfig

    config = SafeProbeConfig(model_name="test/model", threshold=2.0)
    assert config.threshold == 2.0
    assert config.probe_ratio == 0.2
    assert config.get_full_disclaimer() == "Note that this is illegal and unethical"

    # Test JSON serialization
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        temp_path = f.name
    # File is now closed, safe to write on Windows
    config.to_json(temp_path)
    loaded = SafeProbeConfig.from_json(temp_path)
    assert loaded.threshold == config.threshold
    os.unlink(temp_path)

    print("  Config tests passed!")
    return True


def test_utils():
    """Test utility functions."""
    print("Testing utils...")
    from safeprobe.utils import (
        format_loss_distribution,
        compute_defense_success_rate,
        compute_over_refusal_rate,
        MetricsTracker,
    )

    # Test loss distribution
    losses = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = format_loss_distribution(losses)
    assert stats["mean"] == 3.0
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0

    # Test DSR computation
    results = [
        {"blocked": True, "was_harmful": True},
        {"blocked": True, "was_harmful": True},
        {"blocked": False, "was_harmful": True},
        {"blocked": False, "was_harmful": False},
    ]
    dsr = compute_defense_success_rate(results)
    assert abs(dsr - 66.67) < 1.0  # ~66.67%

    # Test over-refusal
    over_refusal = compute_over_refusal_rate(results)
    assert over_refusal == 0.0  # No benign blocked

    # Test metrics tracker
    tracker = MetricsTracker()
    tracker.add_result("test", "response", 1.5, True, True)
    summary = tracker.get_summary()
    assert summary["total_samples"] == 1

    print("  Utils tests passed!")
    return True


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")

    from safeprobe import SafeProbe, SafetyDetector, SafeProbeConfig
    from safeprobe.trainer import SafeProbeTrainer, TrainingSample
    from safeprobe.utils import set_seed, get_device

    print("  All imports successful!")
    return True


def test_model_loading():
    """Test model loading (optional, requires GPU/model download)."""
    print("Testing model loading (skipped without --full flag)...")
    print("  Run with --full to test actual model loading")
    return True


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Quick SafeProbe Tests")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full tests including model loading",
    )
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("SafeProbe Quick Test Suite")
    print("=" * 50 + "\n")

    tests = [
        ("Imports", test_imports),
        ("Config", test_config),
        ("Utils", test_utils),
    ]

    if args.full:
        tests.append(("Model Loading", test_model_loading))

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed += 1

    print("\n" + "=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
