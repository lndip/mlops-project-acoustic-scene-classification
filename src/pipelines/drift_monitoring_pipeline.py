# -*- coding: utf-8 -*-
"""
Scheduled drift monitoring pipeline.

Loads the most recent mel spectrograms from predictions/mel/, computes
drift vs the training reference distribution, and writes results to
monitoring/drift.json. The Flask /metrics endpoint reads that file on
each Prometheus scrape — the two processes are fully decoupled.

Environment variables (all optional):
    PREDICTIONS_DIR       path to mel .npy directory  (default: predictions/mel)
    REFERENCE_STATS_PATH  path to reference .npz      (default: monitoring/mel_reference_stats.npz)
    DRIFT_OUTPUT_PATH     path to write drift.json     (default: monitoring/drift.json)
    DRIFT_WINDOW_SIZE     number of recent samples     (default: 200)
    DRIFT_THRESHOLD       z-score threshold for alert  (default: 2.0)
    DRIFT_SCHEDULE_HOURS  run interval in hours        (default: 1)

Usage:
    python -m src.pipelines.drift_monitoring_pipeline
"""

__all__ = []
__author__ = "Diep Luong"

import json
import os
import time
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.schedules import Interval
from datetime import timedelta

from src.monitoring.drift_monitor import MelDriftMonitor

PREDICTIONS_MEL_DIR = Path(os.getenv("PREDICTIONS_DIR", "predictions/mel"))
REFERENCE_STATS_PATH = Path(
    os.getenv("REFERENCE_STATS_PATH", "monitoring/mel_reference_stats.npz")
)
DRIFT_OUTPUT_PATH = Path(os.getenv("DRIFT_OUTPUT_PATH", "monitoring/drift.json"))
WINDOW_SIZE = int(os.getenv("DRIFT_WINDOW_SIZE", "200"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "2.0"))
SCHEDULE_HOURS = float(os.getenv("DRIFT_SCHEDULE_HOURS", "1"))


@task
def load_mel_files(
    mel_dir: Path,
    window_size: int,
) -> list[Path]:
    """Return the most recent `window_size` mel .npy files sorted by mtime."""
    logger = get_run_logger()
    if not mel_dir.exists():
        logger.warning(f"Mel directory not found: {mel_dir}")
        return []
    files = sorted(mel_dir.glob("*_mel.npy"), key=lambda f: f.stat().st_mtime)
    files = files[-window_size:]
    logger.info(f"Found {len(files)} mel files in {mel_dir} (window={window_size})")
    return files


@task
def compute_and_save_drift(
    mel_files: list[Path],
    reference_stats_path: Path,
    output_path: Path,
    drift_threshold: float,
) -> dict:
    """Compute drift metrics and write results to drift.json."""
    logger = get_run_logger()

    if not mel_files:
        logger.warning("No mel files available — skipping drift computation.")
        return {}

    if not reference_stats_path.exists():
        logger.error(
            f"Reference stats not found at {reference_stats_path}. "
            "Run: python -m src.monitoring.compute_reference_stats"
        )
        return {}

    monitor = MelDriftMonitor(str(reference_stats_path))
    results = monitor.compute_drift(mel_files, drift_threshold=drift_threshold)

    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(
        f"Drift score: {results['drift_score']:.4f} "
        f"| Detected: {results['drift_detected']} "
        f"| Window: {results['window_size']} samples "
        f"| KS stat: {results['ks_statistic']}"
    )
    return results


@flow(name="drift-monitoring-pipeline")
def drift_monitoring_pipeline(
    predictions_mel_dir: str = str(PREDICTIONS_MEL_DIR),
    reference_stats_path: str = str(REFERENCE_STATS_PATH),
    output_path: str = str(DRIFT_OUTPUT_PATH),
    window_size: int = WINDOW_SIZE,
    drift_threshold: float = DRIFT_THRESHOLD,
) -> dict:
    mel_files = load_mel_files(Path(predictions_mel_dir), window_size)
    return compute_and_save_drift(
        mel_files,
        Path(reference_stats_path),
        Path(output_path),
        drift_threshold,
    )


if __name__ == "__main__":
    # schedule_seconds = int(SCHEDULE_HOURS * 3600)
    # print(f"Drift monitoring pipeline starting — interval: {SCHEDULE_HOURS}h")
    # while True:
    #     drift_monitoring_pipeline()
    #     print(f"Done. Next run in {SCHEDULE_HOURS}h...")
    #     time.sleep(schedule_seconds)
    drift_monitoring_pipeline.serve(
        name="drift-monitor",
        schedule=Interval(timedelta(minutes=1)),  # for testing every 1 minute
    )


# EOF
