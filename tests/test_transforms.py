import torch

from src.transforms.mel_spectrogram import MelSpectrogram


def _make_transform():
    return MelSpectrogram(n_fft=512, hop_length=256, n_mel=64, sr=22050)


def test_mel_returns_three_tensors():
    transform = _make_transform()
    transform.eval()
    audio = torch.randn(1, 22050)
    with torch.no_grad():
        out = transform(audio)
    assert len(out) == 3


def test_mel_output_shape():
    transform = _make_transform()
    transform.eval()
    audio = torch.randn(1, 22050)
    with torch.no_grad():
        _, _, mel = transform(audio)
    assert mel.ndim == 4  # (B, C, T, n_mel)
    assert mel.shape[1] == 1  # single channel
    assert mel.shape[3] == 64  # n_mel


def test_mel_output_is_finite():
    transform = _make_transform()
    transform.eval()
    audio = torch.randn(1, 22050)
    with torch.no_grad():
        _, _, mel = transform(audio)
    assert torch.isfinite(mel).all()


def test_mel_batch_preserves_batch_dim():
    transform = _make_transform()
    transform.eval()
    # (B, 1, T) — spectrogram squeezes channel dim
    audio = torch.randn(3, 1, 22050)
    with torch.no_grad():
        _, _, mel = transform(audio)
    assert mel.shape[0] == 3
    assert mel.shape[3] == 64
