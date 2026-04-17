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
    predictions = []

    for f in tqdm(file_list):
        prediction = inference_core.predict(f)
        predictions.append(prediction)

    return predictions


# EOF
