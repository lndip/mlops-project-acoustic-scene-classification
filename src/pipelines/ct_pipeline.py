# -*- coding: utf-8 -*-
"""
Continuous training watcher — runs on the host (not inside Docker).

Checks two signals on a schedule:
  1. Drift detected: reads monitoring/drift.json written by the drift monitor container.
  2. Data change: runs `dvc status train` to check if deps (data, code, config) changed.

If either signal is active and the cooldown has elapsed, triggers `dvc repro train`.

Run once (manual trigger):
    python -m src.pipelines.ct_pipeline

Run as a long-lived scheduled process:
    python -m src.pipelines.ct_pipeline --scheduled
"""

__all__ = []
__author__ = "Diep Luong"

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.schedules import Interval

DRIFT_JSON = Path("monitoring/drift.json")
COOLDOWN_FILE = Path("monitoring/ct_last_triggered.txt")
COOLDOWN_HOURS = 6
CHECK_INTERVAL_HOURS = 1


@task
def check_drift() -> bool:
    if not DRIFT_JSON.exists():
        return False
    try:
        with open(DRIFT_JSON) as f:
            return bool(json.load(f).get("drift_detected", False))
    except (json.JSONDecodeError, KeyError):
        return False


@task
def check_data_changed() -> bool:
    result = subprocess.run(
        ["dvc", "status", "train"],
        capture_output=True,
        text=True,
    )
    # `dvc status` prints nothing and exits 0 when the stage is up to date
    return bool(result.stdout.strip())


@task
def cooldown_elapsed() -> bool:
    if not COOLDOWN_FILE.exists():
        return True
    last = datetime.fromisoformat(COOLDOWN_FILE.read_text().strip())
    return datetime.now(timezone.utc) - last > timedelta(hours=COOLDOWN_HOURS)


@task
def retrain() -> bool:
    logger = get_run_logger()
    result = subprocess.run(
        ["dvc", "repro", "train"],
        capture_output=True,
        text=True,
    )
    logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        return False
    COOLDOWN_FILE.write_text(datetime.now(timezone.utc).isoformat())
    return True


@flow(name="ct-pipeline")
def ct_pipeline():
    logger = get_run_logger()

    drift = check_drift()
    data_changed = check_data_changed()

    if not drift and not data_changed:
        logger.info("No drift and no data change — skipping retraining.")
        return

    if not cooldown_elapsed():
        logger.info(
            f"Trigger detected but cooldown has not elapsed ({COOLDOWN_HOURS}h) — skipping."
        )
        return

    reason = []
    if drift:
        reason.append("drift detected")
    if data_changed:
        reason.append("data changed")
    logger.info(f"Retraining triggered: {', '.join(reason)}.")

    success = retrain()
    if success:
        logger.info("Retraining complete. Redeploy with: docker compose up --build")
    else:
        logger.error("dvc repro train failed — check logs.")


import sys

if __name__ == "__main__":
    if "--scheduled" in sys.argv:
        ct_pipeline.serve(
            name="ct-watcher",
            schedule=Interval(timedelta(minutes=1)),
        )
    else:
        ct_pipeline()
