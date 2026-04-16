# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"

from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp


class MelDriftMonitor:
    """
    Computes drift between production mel spectrograms and the training reference
    distribution using mean z-score per mel band and KS test.
    """

    def __init__(self, reference_stats_path: str) -> None:
        stats = np.load(reference_stats_path)
        self._ref_mean = stats["mean"]           # (n_mel,)
        self._ref_std = stats["std"]             # (n_mel,)
        self._ref_band_means = stats["band_means"]  # (N_train, n_mel)

    def compute_drift(
        self,
        mel_files: list[Path],
        drift_threshold: float = 2.0,
    ) -> dict:
        """
        Compute drift metrics over a window of mel spectrogram .npy files.

        Each file is expected to contain an array of shape (1, t, n_mel) or
        (1, 1, t, n_mel) as saved by InferenceCore.log_prediction().

        Primary drift score: mean absolute z-score of window band means vs
        training band means. Scores above drift_threshold flag drift.

        KS test is additionally run per band when the window has >= 30 samples.

        Returns a dict ready to be written to monitoring/drift.json.
        """
        band_means = []
        for f in mel_files:
            mel = np.load(f)           # (1, t, n_mel) or (1, 1, t, n_mel)
            mel = mel.squeeze()        # (t, n_mel)
            band_means.append(mel.mean(axis=0))   # (n_mel,)

        band_means = np.stack(band_means)          # (W, n_mel)
        window_mean = band_means.mean(axis=0)      # (n_mel,)

        # Mean absolute z-score across bands (primary scalar metric)
        z_scores = np.abs((window_mean - self._ref_mean) / (self._ref_std + 1e-8))
        drift_score = float(z_scores.mean())

        # Per-band KS test (requires >= 30 production samples for reliability)
        ks_statistic, ks_p_value = None, None
        if len(mel_files) >= 30:
            ks_stats, ks_pvals = [], []
            for i in range(band_means.shape[1]):
                stat, pval = ks_2samp(self._ref_band_means[:, i], band_means[:, i])
                ks_stats.append(stat)
                ks_pvals.append(pval)
            ks_statistic = float(np.mean(ks_stats))
            ks_p_value = float(np.mean(ks_pvals))

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "window_size": len(mel_files),
            "drift_score": drift_score,
            "drift_detected": bool(drift_score > drift_threshold),
            "ks_statistic": ks_statistic,
            "ks_p_value": ks_p_value,
        }


# EOF
