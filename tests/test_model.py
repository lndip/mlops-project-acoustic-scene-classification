import torch
import pytest
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

SETTINGS_DIR = str((Path(__file__).parent.parent / "settings").resolve())


@pytest.fixture(autouse=True)
def reset_hydra():
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def _load_model():
    with initialize_config_dir(config_dir=SETTINGS_DIR, version_base=None):
        cfg = compose(config_name="training_config")
        return instantiate(cfg.model)


def test_crnn_instantiates_from_config():
    model = _load_model()
    assert model is not None


def test_crnn_forward_output_shape():
    model = _load_model()
    model.eval()
    # 3 stride-2 CNN layers → T and F must each be divisible by 8
    # RNN input_size=256 = 32 channels × 8 freq bins after downsampling
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 10)  # batch=2, n_classes=10


def test_crnn_forward_is_deterministic():
    model = _load_model()
    model.eval()
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2)
