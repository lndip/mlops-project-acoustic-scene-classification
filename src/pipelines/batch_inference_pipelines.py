# -*- coding: utf-8 -*-
""" """
__all__ = []
__author__ = "Diep Luong"


from typing import Union
from prefect import flow, task
from pathlib import Path
from omegaconf import DictConfig
from hydra.utils import instantiate
import pandas as pd
from torch.nn import Module

@task
def load_model(config) -> Module:
    model_loader = instantiate(config)
    return model_loader.get_model()


@task
def load_files(
    input_dir: Union[str, Path],
) -> list[Path]:
    return list(Path(input_dir).glob("*.wav"))


@task
def run_batch_inference(
    inference_core: Module,
    file_list: list[Path],
) -> pd.DataFrame:
    from src.inference.batch_inference import run_batch

    return run_batch(inference_core, file_list)


@flow
def batch_inference_pipeline(
    config: DictConfig,
) -> Path:
    model = load_model(config.inference.model_loader)
    core = instantiate(config.inference.core)(model=model)
    file_list = load_files(config.data.inference_dir)
    df = run_batch_inference(core, file_list)

    out_path = Path("predictions.csv")
    df.to_csv(out_path, index=False)
    print("Saved:", out_path)

    return out_path


import hydra
from omegaconf import DictConfig
import os

cwd = os.getcwd()
config_path = Path(cwd) / "settings"


@hydra.main(
    version_base=None, config_path=str(config_path), config_name="inference_config"
)
def run_pipeline(config: DictConfig):
    batch_inference_pipeline(config)


if __name__ == "__main__":
    run_pipeline()

# EOF
