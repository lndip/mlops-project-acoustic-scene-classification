# -*- coding: utf-8 -*-
"""Orchestrates the full bronze -> silver -> gold data ingestion pipeline."""

__all__ = []
__author__ = "Diep Luong"

from pathlib import Path
from logging import getLogger

from .bronze import ingest_bronze, RAW_DATA_DIR, BRONZE_DIR
from .silver import build_silver, SILVER_DIR
from .gold import build_gold, GOLD_DIR

logger = getLogger(__name__)


def run_pipeline(
    raw_data_dir: Path = RAW_DATA_DIR,
    bronze_dir: Path = BRONZE_DIR,
    silver_dir: Path = SILVER_DIR,
    gold_dir: Path = GOLD_DIR,
) -> None:
    logger.info("=== bronze ===")
    ingest_bronze(raw_data_dir, bronze_dir)

    logger.info("=== silver ===")
    build_silver(bronze_dir, silver_dir)

    logger.info("=== gold ===")
    build_gold(silver_dir, gold_dir)

    logger.info("Pipeline complete. Gold metadata at %s", gold_dir / "metadata.csv")


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_pipeline()


# EOF
