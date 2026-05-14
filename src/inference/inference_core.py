# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torch.nn import Module
from torch import Tensor
from torchaudio import load
from torchaudio.functional import resample

import uuid
from pathlib import Path
import numpy as np
import pandas as pd


def _generate_id() -> str:
    return uuid.uuid4().hex[:7]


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
        logits, mel = self._model(audio, return_features=True)
        probs = logits.softmax(dim=-1)

        if self._labels is not None:
            label = self._labels[probs.argmax(dim=-1).item()]
        else:
            label = probs.argmax(dim=-1).item()

        return {
            "predicted_scene": label,
            "confidence": float(probs[0].max()),
            "input_audio": audio.cpu().numpy(),
            "input_mel": mel.cpu().numpy(),
            "sr": self._inference_sr,
        }

    def log_prediction(
        self,
        predictions: dict,
        prediction_dir: str = "predictions",
    ):
        pred_id = _generate_id()

        Path(prediction_dir).mkdir(exist_ok=True)
        (Path(prediction_dir) / "audio").mkdir(exist_ok=True)
        (Path(prediction_dir) / "mel").mkdir(exist_ok=True)

        input_audio = predictions.pop("input_audio")
        input_mel = predictions.pop("input_mel")
        np.save(Path(prediction_dir) / "audio" / f"{pred_id}_audio.npy", input_audio)
        np.save(Path(prediction_dir) / "mel" / f"{pred_id}_mel.npy", input_mel)

        header = not Path(prediction_dir).joinpath("predictions.csv").exists()
        predictions["id"] = pred_id
        pd.DataFrame([predictions]).to_csv(
            Path(prediction_dir) / "predictions.csv",
            mode="a",
            header=header,
            index=False,
        )

    def _read_audio(
        self,
        file_path: str,
    ) -> Tensor:
        audio, sr = load(file_path)
        if sr != self._inference_sr:
            audio = resample(audio, orig_freq=sr, new_freq=self._inference_sr)
        return audio

    def update_model(self, model: Module):
        self._model = model.to(self._device)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False

# EOF
