# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"

from typing import Any

from torch import Tensor
from torch.nn import Module
from torchmetrics import MetricCollection


class TrainingModule(Module):
    def __init__(
        self,
        model: Module,
        loss_fn: Module,
        input_transform: Module,
        metrics: MetricCollection,
        device: str,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._model = model
        self._loss_fn = loss_fn
        self._input_transform = input_transform

        self._train_metrics = metrics.clone(prefix="train_")
        self._val_metrics = metrics.clone(prefix="val_")
        self._test_metrics = metrics.clone(prefix="test_")

        self._device = device

        self.to(device)
        self._train_metrics.to(device)
        self._val_metrics.to(device)
        self._test_metrics.to(device)

    def forward(
        self,
        audio: Any,
        return_features: bool = False,
    ) -> Any:
        _, _, mel = self._input_transform(audio)
        logits = self._model(mel)
        if return_features:
            return logits, mel
        return logits

    def forward_pass(self, batch: tuple) -> tuple[Tensor, Tensor, Tensor]:
        audio, labels = batch
        audio, labels = audio.to(self._device), labels.to(self._device)
        logits = self(audio)

        loss = self._loss_fn(logits, labels)
        return loss, logits, labels

    def compute_metrics(self, logits: Tensor, labels: Tensor, stage: str):
        preds = logits.softmax(dim=-1).argmax(dim=-1)

        if stage == "train":
            self._train_metrics(preds, labels)
        elif stage == "val":
            self._val_metrics(preds, labels)
        elif stage == "test":
            self._test_metrics(preds, labels)


# EOF
