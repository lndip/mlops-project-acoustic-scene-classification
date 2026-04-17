# -*- coding: utf-8 -*-
"""Bronze layer: ingest raw metadata files as-is, validate schema, persist as CSV."""

__all__ = ["ingest_bronze"]
__author__ = "Diep Luong"

import pandas as pd
from pathlib import Path
from logging import getLogger

logger = getLogger(__name__)

RAW_DATA_DIR = Path("data/raw/development")
BRONZE_DIR = Path("data/bronze")

# Expected schema of the master metadata file from DCASE
_META_EXPECTED_COLUMNS = {"filename", "scene_label", "identifier", "source_label"}
# Expected schema of the evaluation setup files
_EVAL_EXPECTED_COLUMNS = {"filename", "scene_label"}


def _validate_schema(
    df: pd.DataFrame,
    expected: set,
    source: str,
) -> None:
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"[bronze] {source} is missing expected columns: {missing}")


def _validate_no_nulls(
    df: pd.DataFrame,
    columns: list,
    source: str,
) -> None:
    for col in columns:
        n = df[col].isna().sum()
        if n > 0:
            raise ValueError(f"[bronze] {source}: {n} null values in column '{col}'")


def ingest_bronze(
    raw_data_dir: Path = RAW_DATA_DIR,
    bronze_dir: Path = BRONZE_DIR,
) -> None:
    bronze_dir.mkdir(parents=True, exist_ok=True)

    # --- meta.csv ---
    meta = pd.read_csv(raw_data_dir / "meta" / "meta.csv", sep="\t")
    _validate_schema(meta, _META_EXPECTED_COLUMNS, "meta.csv")
    _validate_no_nulls(meta, ["filename", "scene_label"], "meta.csv")
    meta.to_csv(bronze_dir / "meta.csv", index=False)
    logger.info("[bronze] meta.csv: %d rows -> %s", len(meta), bronze_dir / "meta.csv")

    # --- fold1_train.csv ---
    fold_train = pd.read_csv(
        raw_data_dir / "meta" / "evaluation_setup" / "fold1_train.csv", sep="\t"
    )
    _validate_schema(fold_train, _EVAL_EXPECTED_COLUMNS, "fold1_train.csv")
    _validate_no_nulls(fold_train, ["filename"], "fold1_train.csv")
    fold_train.to_csv(bronze_dir / "fold1_train.csv", index=False)
    logger.info(
        "[bronze] fold1_train.csv: %d rows -> %s",
        len(fold_train),
        bronze_dir / "fold1_train.csv",
    )

    # --- fold1_evaluate.csv ---
    fold_eval = pd.read_csv(
        raw_data_dir / "meta" / "evaluation_setup" / "fold1_evaluate.csv", sep="\t"
    )
    _validate_schema(fold_eval, _EVAL_EXPECTED_COLUMNS, "fold1_evaluate.csv")
    _validate_no_nulls(fold_eval, ["filename"], "fold1_evaluate.csv")
    fold_eval.to_csv(bronze_dir / "fold1_evaluate.csv", index=False)
    logger.info(
        "[bronze] fold1_evaluate.csv: %d rows -> %s",
        len(fold_eval),
        bronze_dir / "fold1_evaluate.csv",
    )


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ingest_bronze()


# EOF
