import pandas as pd
import pytest

from src.data_ingestion.bronze import _validate_no_nulls, _validate_schema
from src.data_ingestion.gold import build_gold
from src.data_ingestion.silver import build_silver

# ---------------------------------------------------------------------------
# Bronze validation helpers
# ---------------------------------------------------------------------------


def test_validate_schema_passes():
    df = pd.DataFrame(columns=["filename", "scene_label", "identifier", "source_label"])
    _validate_schema(
        df, {"filename", "scene_label", "identifier", "source_label"}, "test"
    )


def test_validate_schema_raises_on_missing_column():
    df = pd.DataFrame(columns=["filename", "scene_label"])
    with pytest.raises(ValueError, match="missing expected columns"):
        _validate_schema(
            df, {"filename", "scene_label", "identifier", "source_label"}, "test"
        )


def test_validate_no_nulls_passes():
    df = pd.DataFrame({"filename": ["a.wav", "b.wav"]})
    _validate_no_nulls(df, ["filename"], "test")


def test_validate_no_nulls_raises_on_null():
    df = pd.DataFrame({"filename": [None, "b.wav"]})
    with pytest.raises(ValueError, match="null values"):
        _validate_no_nulls(df, ["filename"], "test")


# ---------------------------------------------------------------------------
# Silver layer
# ---------------------------------------------------------------------------


def _write_bronze(tmp_path):
    meta = pd.DataFrame(
        {
            "filename": [f"audio_{i}.wav" for i in range(10)],
            "scene_label": ["airport"] * 5 + ["park"] * 5,
            "identifier": [f"id_{i}" for i in range(10)],
            "source_label": ["a"] * 10,
        }
    )
    fold_train = meta.iloc[:8][["filename", "scene_label"]]
    fold_eval = meta.iloc[8:][["filename", "scene_label"]]

    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()
    meta.to_csv(bronze_dir / "meta.csv", index=False)
    fold_train.to_csv(bronze_dir / "fold1_train.csv", index=False)
    fold_eval.to_csv(bronze_dir / "fold1_evaluate.csv", index=False)
    return bronze_dir


def test_build_silver_produces_expected_columns(tmp_path):
    bronze_dir = _write_bronze(tmp_path)
    silver_dir = tmp_path / "silver"

    build_silver(bronze_dir=bronze_dir, silver_dir=silver_dir)

    result = pd.read_csv(silver_dir / "metadata.csv")
    assert {"filename", "scene_label", "split"} <= set(result.columns)


def test_build_silver_splits_are_valid(tmp_path):
    bronze_dir = _write_bronze(tmp_path)
    silver_dir = tmp_path / "silver"

    build_silver(bronze_dir=bronze_dir, silver_dir=silver_dir)

    result = pd.read_csv(silver_dir / "metadata.csv")
    valid = {"train", "val", "test"}
    assert set(result["split"].dropna().unique()) <= valid


# ---------------------------------------------------------------------------
# Gold layer
# ---------------------------------------------------------------------------


def _write_silver(tmp_path):
    df = pd.DataFrame(
        {
            "filename": [f"audio_{i}.wav" for i in range(6)],
            "scene_label": ["airport", "park", "metro"] * 2,
            "split": ["train", "train", "val", "val", "test", "test"],
            "identifier": ["id"] * 6,
            "source_label": ["a"] * 6,
        }
    )
    silver_dir = tmp_path / "silver"
    silver_dir.mkdir()
    df.to_csv(silver_dir / "metadata.csv", index=False)
    return silver_dir


def test_build_gold_encodes_labels(tmp_path):
    silver_dir = _write_silver(tmp_path)
    gold_dir = tmp_path / "gold"

    build_gold(silver_dir=silver_dir, gold_dir=gold_dir)

    result = pd.read_csv(gold_dir / "metadata.csv")
    assert set(result.columns) == {"filename", "scene_label", "split", "scene_id"}
    assert set(result["scene_id"].unique()) == {0, 1, 2}


def test_build_gold_ids_are_contiguous(tmp_path):
    silver_dir = _write_silver(tmp_path)
    gold_dir = tmp_path / "gold"

    build_gold(silver_dir=silver_dir, gold_dir=gold_dir)

    result = pd.read_csv(gold_dir / "metadata.csv")
    ids = sorted(result["scene_id"].unique().tolist())
    assert ids == list(range(len(ids)))
