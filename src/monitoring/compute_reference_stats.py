# -*- coding: utf-8 -*-
"""
One-time offline script to compute reference mel spectrogram statistics
from training data. Run this from the project root after the gold data
pipeline is complete, before deploying drift monitoring.

The generated monitoring/mel_reference_stats.npz should be committed to
the repo (or tracked with DVC) so it is available inside the Docker image.

Usage:
    python -m src.monitoring.compute_reference_stats
"""
__all__ = []
__author__ = "Diep Luong"

import os
from pathlib import Path

import numpy as np
import torch
import hydra
from hydra import initialize, compose
from hydra.utils import instantiate
from torch.utils.data import DataLoader

cwd = os.getcwd()
config_path = Path(cwd) / "settings"
OUTPUT = Path(cwd) / "monitoring/mel_reference_stats.npz"


@hydra.main(
    version_base=None, config_path=str(config_path), config_name="training_config"
)
def main(config):
    # cwd = os.getcwd()
    # config_path = str("../../settings")

    # with initialize(config_path=config_path, version_base=None):
    #     cfg = compose(config_name="training_config")

    print(config.input_transform)
    print(config.data.train_dataloader.dataset)

    transform = instantiate(config.input_transform)
    transform.eval()
    print("Initialized input transform")

    dataset = instantiate(config.data.train_dataloader.dataset)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    print("Initialized training dataset and dataloader:", len(dataset), "samples")

    print(f"Computing reference stats over {len(dataset)} training samples...")
    band_means = []
    with torch.no_grad():
        for i, (audio, _) in enumerate(loader):
            _, _, mel = transform(audio)   # (1, 1, t, n_mel)
            bm = mel.squeeze().mean(dim=0).numpy()   # (n_mel,)
            band_means.append(bm)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(dataset)}")

    band_means = np.stack(band_means)   # (N_train, n_mel)

    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez(
        OUTPUT,
        mean=band_means.mean(axis=0),   # (n_mel,)
        std=band_means.std(axis=0),     # (n_mel,)
        band_means=band_means,          # (N_train, n_mel) — needed for KS test
    )
    print(f"Saved reference stats: {len(band_means)} samples → {OUTPUT}")


if __name__ == "__main__":
    main()


# EOF
