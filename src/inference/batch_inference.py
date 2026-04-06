# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"

from torch.nn import Module

from pathlib import Path
from pandas import DataFrame
from tqdm import tqdm


def run_batch(
    inference_core: Module,
    file_list: list[Path],
) -> DataFrame:
    results = []

    for f in tqdm(file_list):
        probs, label = inference_core.predict(f)
        results.append(
            {
                "filename": f,
                "predicted_scene": label,
                "confidence": float(probs[0].max()),
            }
        )

    return DataFrame(results)


# EOF
