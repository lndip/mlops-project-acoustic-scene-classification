# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


import pandas as pd
from pathlib import Path
from logging import getLogger

logger = getLogger(__name__)

RAW_DATA_DIR = Path("data/raw/development")
PROCESSED_DATA_DIR = Path("data/processed/development")

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def check_missing(df: pd.DataFrame) -> None:
    missing = df["split"].isna().sum()
    if missing > 0:
        logger.warning("%d samples have no split assigned!", missing)


def check_duplicate(df: pd.DataFrame) -> None:
    duplicates = df["filename"].duplicated().sum()
    if duplicates > 0:
        raise ValueError(f"Found {duplicates} duplicate filenames across splits!")


def build_metadata(
    raw_data_dir: Path,
    processed_data_dir: Path,
    metadata_file: str = "metadata.csv",
) -> None:
    raw_meta = pd.read_csv(raw_data_dir / "meta" / "meta.csv", sep="\t")
    logger.debug("Total samples in raw metadata: %d", len(raw_meta))

    dev_meta = pd.read_csv(
        raw_data_dir / "meta" / "evaluation_setup" / "fold1_train.csv", sep="\t"
    )
    train_meta = dev_meta.sample(frac=0.8, random_state=42)
    val_meta = dev_meta.drop(train_meta.index)
    eval_meta = pd.read_csv(
        raw_data_dir / "meta" / "evaluation_setup" / "fold1_evaluate.csv", sep="\t"
    )

    train_meta["split"] = "train"
    val_meta["split"] = "val"
    eval_meta["split"] = "test"

    splits_df = pd.concat(
        [
            train_meta[["filename", "split"]],
            val_meta[["filename", "split"]],
            eval_meta[["filename", "split"]],
        ],
        ignore_index=True,
    )
    check_duplicate(splits_df)

    logger.debug("Total samples in splits: %d", len(splits_df))

    raw_meta = raw_meta.merge(splits_df, on="filename", how="left")

    check_missing(raw_meta)

    # save processed metadata
    raw_meta.to_csv(processed_data_dir / metadata_file, index=False)


if __name__ == "__main__":
    build_metadata(RAW_DATA_DIR, PROCESSED_DATA_DIR)


# EOF
