import torch
from unittest.mock import MagicMock

from src.inference.inference_core import InferenceCore

N_CLASSES = 10


def _make_core(labels=None):
    mock_model = MagicMock()
    # InferenceCore calls model(audio, return_features=True) → (logits, mel)
    mock_model.return_value = (
        torch.randn(1, N_CLASSES),
        torch.randn(1, 1, 22, 64),
    )
    return InferenceCore(model=mock_model, device="cpu", labels=labels)


def test_forward_returns_expected_keys():
    core = _make_core()
    result = core.forward(torch.randn(1, 22050))
    assert {
        "predicted_scene",
        "confidence",
        "input_audio",
        "input_mel",
        "sr",
    } <= result.keys()


def test_confidence_is_valid_probability():
    core = _make_core()
    result = core.forward(torch.randn(1, 22050))
    assert 0.0 <= result["confidence"] <= 1.0


def test_predicted_scene_uses_label_list():
    labels = [f"class_{i}" for i in range(N_CLASSES)]
    core = _make_core(labels=labels)
    result = core.forward(torch.randn(1, 22050))
    assert result["predicted_scene"] in labels


def test_predicted_scene_is_int_without_labels():
    core = _make_core(labels=None)
    result = core.forward(torch.randn(1, 22050))
    assert isinstance(result["predicted_scene"], int)
