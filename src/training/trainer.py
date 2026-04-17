# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


from torch import no_grad
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.nn import Module


class Trainer:
    def __init__(
        self,
        module: Module,
        optimizer: Optimizer,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._module = module
        self._optimizer = optimizer

    def train_epoch(self, dataloader: DataLoader) -> dict:
        self._module.train()
        self._module._train_metrics.reset()

        total_loss = 0.0

        for batch in dataloader:
            self._optimizer.zero_grad()

            loss, logits, labels = self._module.forward_pass(batch)
            loss.backward()
            self._optimizer.step()

            total_loss += loss.item()
            self._module.compute_metrics(logits, labels, "train")

        metrics = self._module._train_metrics.compute()
        metrics["train_loss"] = total_loss / len(dataloader)
        return metrics

    def validate(self, dataloader: DataLoader) -> dict:
        self._module.eval()
        self._module._val_metrics.reset()

        total_loss = 0.0

        with no_grad():
            for batch in dataloader:
                loss, logits, labels = self._module.forward_pass(batch)
                total_loss += loss.item()
                self._module.compute_metrics(logits, labels, "val")

        metrics = self._module._val_metrics.compute()
        metrics["val_loss"] = total_loss / len(dataloader)
        return metrics

    def test(self, dataloader: DataLoader) -> dict:
        self._module.eval()
        self._module._test_metrics.reset()

        with no_grad():
            for batch in dataloader:
                _, logits, labels = self._module.forward_pass(batch)
                self._module.compute_metrics(logits, labels, "test")

        return self._module._test_metrics.compute()


# EOF
