# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"

from torch import Tensor, no_grad
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection

from hydra.utils import instantiate
from typing import Any


class Trainer:
    def __init__(
        self,
        config: Any,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self._model = instantiate(config.model)
        self._optimizer = instantiate(config.optimizer)
        self._optimizer = self._optimizer(self._model.parameters())

        self._loss_function = instantiate(config.loss_function)
        self._input_transform = instantiate(config.input_transform)

        metrics = instantiate(config.metrics)
        self._train_metrics = metrics.clone(prefix="train_")
        self._val_metrics = metrics.clone(prefix="val_")
        self._test_metrics = metrics.clone(prefix="test_")

        self._device = config.device

        self._model.to(self._device)
        self._input_transform.to(self._device)
        self._train_metrics.to(self._device)
        self._val_metrics.to(self._device)
        self._test_metrics.to(self._device)

    def _forward(
        self,
        batch: tuple,
    ):
        audio, labels = batch
        audio, labels = audio.to(self._device), labels.to(self._device)

        inputs = self._get_input_representation(audio)
        logits = self._model(inputs)

        loss = self._loss_function(logits, labels)

        return loss, logits, labels

    def _train_step(
        self,
        train_dataloader: DataLoader,
    ):
        self._model.train()
        self._train_metrics.reset()
        total_loss = 0.0

        for batch in train_dataloader:
            self._optimizer.zero_grad()
            loss, logits, labels = self._forward(batch)

            loss.backward()
            self._optimizer.step()

            total_loss += loss.item()
            self._calculate_metrics(logits, labels, stage="train")

        metrics = self._train_metrics.compute()
        metrics["train_loss"] = total_loss / len(train_dataloader)
        return metrics

    def _val_step(
        self,
        val_dataloader: DataLoader,
    ):
        self._model.eval()
        self._val_metrics.reset()
        total_loss = 0.0

        with no_grad():
            for batch in val_dataloader:
                loss, logits, labels = self._forward(batch)
                total_loss += loss.item()
                self._calculate_metrics(logits, labels, stage="val")

        metrics = self._val_metrics.compute()
        metrics["val_loss"] = total_loss / len(val_dataloader)
        return metrics

    def _test_step(
        self,
        test_dataloader: DataLoader,
    ):
        self._model.eval()
        self._test_metrics.reset()

        with no_grad():
            for batch in test_dataloader:
                _, logits, labels = self._forward(batch)
                self._calculate_metrics(logits, labels, stage="test")

        metrics = self._test_metrics.compute()
        return metrics

    def _get_input_representation(
        self,
        audio: tuple,
    ) -> Tensor:
        _, _, mel = self._input_transform(audio)
        return mel

    def _calculate_metrics(
        self,
        logits: Tensor,
        labels: Tensor,
        stage: str,
    ):
        preds = logits.softmax(dim=-1).argmax(dim=-1)
        if stage == "train":
            self._train_metrics(preds, labels)
        elif stage == "val":
            self._val_metrics(preds, labels)
        elif stage == "test":
            self._test_metrics(preds, labels)


# EOF
