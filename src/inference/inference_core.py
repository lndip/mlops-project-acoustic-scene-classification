# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


from torch.nn import Module
from torch import Tensor
from torchaudio import load
from torchaudio.functional import resample
import mlflow


class InferenceCore(Module):
    def __init__(
        self,
        model: Module,
        device: str,
        *args,
        labels: list[str] = None,
        inference_sr: int = 22050,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self._model = model
        self._labels = labels
        self._device = device
        self._inference_sr = inference_sr
        self.to(device)

        # set the model to evaluation mode and disable gradient computation
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False

    def predict(
        self,
        file_path: str,
    ) -> tuple[Tensor, str | None]:
        audio = self._read_audio(file_path)
        return self.forward(audio)

    def forward(
        self,
        audio: Tensor,
    ) -> tuple:
        audio = audio.to(self._device)
        logits = self._model(audio)
        probs = logits.softmax(dim=-1)

        if self._labels is not None:
            label = self._labels[probs.argmax(dim=-1).item()]
            return probs, label
        return probs, probs.argmax(dim=-1).item()

    def _read_audio(
        self,
        file_path: str,
    ) -> Tensor:
        audio, sr = load(file_path)
        if sr != self._inference_sr:
            audio = resample(audio, orig_freq=sr, new_freq=self._inference_sr)
        return audio


# EOF
