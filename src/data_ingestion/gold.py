# -*- coding: utf-8 -*-
"""Gold layer: encode labels, select ML-ready columns, validate for training."""

__all__ = ["build_gold"]
__author__ = "Diep Luong"

import pandas as pd
from pathlib import Path
from logging import getLogger

logger = getLogger(__name__)

SILVER_DIR = Path("data/silver")
GOLD_DIR = Path("data/gold")

# Only columns consumed by ASCDataset — nothing extra
_GOLD_COLUMNS = ["filename", "scene_label", "split", "scene_id"]


def _validate_gold(
    df: pd.DataFrame,
    n_classes: int,
) -> None:
    null_ids = df["scene_id"].isna().sum()
    if null_ids > 0:
        raise ValueError(f"[gold] {null_ids} samples have null scene_id after encoding")

    ids = sorted(df["scene_id"].unique().astype(int).tolist())
    expected = list(range(n_classes))
    if ids != expected:
        raise ValueError(
            f"[gold] scene_id is not contiguous 0..{n_classes - 1}: got {ids}"
        )


def build_gold(
    silver_dir: Path = SILVER_DIR,
    gold_dir: Path = GOLD_DIR,
    metadata_file: str = "metadata.csv",
) -> None:
    gold_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(silver_dir / metadata_file)

    # drop samples not assigned to any split (present in meta.csv but not in fold files)
    unassigned = df["split"].isna().sum()
    if unassigned > 0:
        logger.info("[gold] dropping %d unassigned samples", unassigned)
        df = df.dropna(subset=["split"])

    # encode scene_label -> scene_id (sorted for determinism across runs)
    scene_labels = sorted(df["scene_label"].unique())
    label_map = {label: idx for idx, label in enumerate(scene_labels)}
    df = df.assign(scene_id=df["scene_label"].map(label_map))
    logger.info("[gold] label encoding (%d classes): %s", len(label_map), label_map)

    _validate_gold(df, n_classes=len(label_map))

    df = df[_GOLD_COLUMNS]

    df.to_csv(gold_dir / metadata_file, index=False)
    logger.info(
        "[gold] saved %d rows, %d classes -> %s",
        len(df),
        len(label_map),
        gold_dir / metadata_file,
    )


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_gold()


# EOF
