# -*- coding: utf-8 -*-
"""Silver layer: merge metadata with split assignments, validate integrity."""

__all__ = ["build_silver"]
__author__ = "Diep Luong"

import pandas as pd
from pathlib import Path
from logging import getLogger

logger = getLogger(__name__)

BRONZE_DIR = Path("data/bronze")
SILVER_DIR = Path("data/silver")

_VALID_SPLITS = {"train", "val", "test"}


def _validate_no_duplicate_files(
    df: pd.DataFrame,
) -> None:
    dupes = df["filename"].duplicated().sum()
    if dupes > 0:
        raise ValueError(f"[silver] {dupes} duplicate filenames found across splits")


def _validate_splits(
    df: pd.DataFrame,
) -> None:
    missing = df["split"].isna().sum()
    if missing > 0:
        # warn rather than raise — samples outside evaluation setup are expected
        # (e.g. leaderboard-only recordings present in meta.csv but not in fold files)
        logger.warning(
            "[silver] %d samples have no split assigned — they will be dropped at gold",
            missing,
        )

    invalid = set(df["split"].dropna().unique()) - _VALID_SPLITS
    if invalid:
        raise ValueError(f"[silver] unexpected split values: {invalid}")


def build_silver(
    bronze_dir: Path = BRONZE_DIR,
    silver_dir: Path = SILVER_DIR,
    metadata_file: str = "metadata.csv",
    train_val_split: float = 0.8,
    random_state: int = 42,
) -> None:
    silver_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(bronze_dir / "meta.csv")
    fold_train = pd.read_csv(bronze_dir / "fold1_train.csv")
    fold_eval = pd.read_csv(bronze_dir / "fold1_evaluate.csv")

    # split fold1_train into train / val
    train_meta = fold_train.sample(frac=train_val_split, random_state=random_state)
    val_meta = fold_train.drop(train_meta.index)

    train_meta = train_meta.assign(split="train")
    val_meta = val_meta.assign(split="val")
    fold_eval = fold_eval.assign(split="test")

    splits = pd.concat(
        [
            train_meta[["filename", "split"]],
            val_meta[["filename", "split"]],
            fold_eval[["filename", "split"]],
        ],
        ignore_index=True,
    )

    _validate_no_duplicate_files(splits)

    df = meta.merge(splits, on="filename", how="left")

    _validate_splits(df)

    logger.info(
        "[silver] split sizes — train: %d, val: %d, test: %d, unassigned: %d",
        (df["split"] == "train").sum(),
        (df["split"] == "val").sum(),
        (df["split"] == "test").sum(),
        df["split"].isna().sum(),
    )

    df.to_csv(silver_dir / metadata_file, index=False)
    logger.info("[silver] saved %d rows -> %s", len(df), silver_dir / metadata_file)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_silver()


# EOF
