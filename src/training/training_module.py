# -*- coding: utf-8 -*-
"""

"""
__all__ = []
__author__= "Diep Luong"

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
    ) -> None:
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.input_transform = input_transform

        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")

        self.device = device

        self.to(device)
        self.train_metrics.to(device)
        self.val_metrics.to(device)
        self.test_metrics.to(device)

    def forward(self, inputs: Any,) -> Tensor:
        return self.model(inputs)

    def forward_training(self, batch: tuple) -> tuple[Tensor, Tensor, Tensor]:
        audio, labels = batch
        audio, labels = audio.to(self.device), labels.to(self.device)

        _, _, mel = self.input_transform(audio)
        logits = self(mel)

        loss = self.loss_fn(logits, labels)
        return loss, logits, labels

    def compute_metrics(self, logits: Tensor, labels: Tensor, stage: str):
        preds = logits.softmax(dim=-1).argmax(dim=-1)

        if stage == "train":
            self.train_metrics(preds, labels)
        elif stage == "val":
            self.val_metrics(preds, labels)
        elif stage == "test":
            self.test_metrics(preds, labels)


#EOF