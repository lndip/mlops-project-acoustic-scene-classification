# -*- coding: utf-8 -*-
"""

"""
__all__ = []
__author__= "Diep Luong"


from torch import no_grad
from torch.optim import Optimizer
from torch.utils.data import DataLoader


class Trainer():
    def __init__(
        self,
        module,
        optimizer: Optimizer,
    ) -> None:
        self.module = module
        self.optimizer = optimizer

    def train_epoch(self, dataloader: DataLoader) -> dict:
        self.module.train()
        self.module.train_metrics.reset()

        total_loss = 0.0

        for batch in dataloader:
            self.optimizer.zero_grad()

            loss, logits, labels = self.module.forward_training(batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            self.module.compute_metrics(logits, labels, "train")

        metrics = self.module.train_metrics.compute()
        metrics["train_loss"] = total_loss / len(dataloader)
        return metrics

    def validate(self, dataloader: DataLoader) -> dict:
        self.module.eval()
        self.module.val_metrics.reset()

        total_loss = 0.0

        with no_grad():
            for batch in dataloader:
                loss, logits, labels = self.module.forward_training(batch)
                total_loss += loss.item()
                self.module.compute_metrics(logits, labels, "val")

        metrics = self.module.val_metrics.compute()
        metrics["val_loss"] = total_loss / len(dataloader)
        return metrics

    def test(self, dataloader: DataLoader) -> dict:
        self.module.eval()
        self.module.test_metrics.reset()

        with no_grad():
            for batch in dataloader:
                _, logits, labels = self.module.forward_training(batch)
                self.module.compute_metrics(logits, labels, "test")

        return self.module.test_metrics.compute()


#EOF