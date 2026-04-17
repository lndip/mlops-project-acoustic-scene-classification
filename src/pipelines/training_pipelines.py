# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


import mlflow
from prefect import flow, task, get_run_logger
from hydra.utils import instantiate
from pathlib import Path

from torch import save as pt_save, load as pt_load

from src.training.training_module import TrainingModule
from src.training.trainer import Trainer
from src.pipelines.promotion_pipelines import promotion_pipeline


@task(retries=2, retry_delay_seconds=10)
def train_and_evaluate(
    config,
):
    logger = get_run_logger()

    # Data
    train_loader = instantiate(config.data.train_dataloader)
    val_loader = instantiate(config.data.val_dataloader)
    test_loader = instantiate(config.data.test_dataloader)

    # Module
    model = instantiate(config.model)
    loss_fn = instantiate(config.loss_function)
    input_transform = instantiate(config.input_transform)
    metrics = instantiate(config.metrics)

    module = TrainingModule(
        model=model,
        loss_fn=loss_fn,
        input_transform=input_transform,
        metrics=metrics,
        device=config.device,
    ).to(config.device)

    # Trainer
    optimizer = instantiate(config.optimizer)(params=module.parameters())
    trainer = Trainer(module=module, optimizer=optimizer)

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = None

    for epoch in range(config.epochs):
        train_metrics = trainer.train_epoch(train_loader)
        val_metrics = trainer.validate(val_loader)

        metrics = {**train_metrics, **val_metrics}
        mlflow.log_metrics(metrics, step=epoch)

        logger.info(
            f"Epoch {epoch} | "
            f"Train Loss={metrics['train_loss']:.4f}, "
            f"Val Loss={metrics['val_loss']:.4f}"
        )

        # Early stopping
        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            patience_counter = 0

            best_model_path = Path("model", f"best_model.pth")
            best_model_path.parent.mkdir(exist_ok=True)

            pt_save(module.state_dict(), best_model_path)

            mlflow.log_metric("best_val_loss", best_val_loss, step=epoch)
            mlflow.pytorch.log_model(module, artifact_path="model/best_model")

        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Load best model
    if best_model_path and Path(best_model_path).exists():
        module.load_state_dict(pt_load(best_model_path, map_location=config.device))

    # Testing
    test_metrics = trainer.test(test_loader)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/model/best_model"

    return {
        "metrics": test_metrics,
        "best_val_loss": best_val_loss,
        "model_uri": model_uri,
    }


@task
def validate_model_for_registry(
    results,
    config,
):
    logger = get_run_logger()

    metrics = results["metrics"]
    acc = metrics.get("test_accuracy", 0.0)
    logger.info(f"Test accuracy: {acc:.4f}")

    assert (
        acc >= config.mlflow.registry.acc_threshold
    ), f"Model accuracy {acc:.4f} is below the registry threshold {config.mlflow.registry.acc_threshold}"

    return True


@task
def register_candidate(
    client,
    results,
    config,
):
    registered = mlflow.register_model(
        model_uri=results["model_uri"],
        name=config.mlflow.registry.registered_model_name,
    )

    client.set_model_version_tag(
        name=config.mlflow.registry.registered_model_name,
        version=registered.version,
        key="promotion_status",
        value="candidate",
    )

    return registered.version


@flow(name="training-pipeline")
def training_pipeline(config, promote: bool = True):
    logger = get_run_logger()

    # MLflow setup
    mlflow.set_tracking_uri(config.mlflow.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow.mlflow_experiment_name)
    client = mlflow.tracking.MlflowClient()

    with mlflow.start_run(run_name=config.mlflow.mlflow_run_name):
        results = train_and_evaluate(config)

        if validate_model_for_registry(results, config):
            version = register_candidate(client, results, config)
            logger.info(f"Registered model version: {version}")

    if promote:
        promotion_pipeline(config)


import hydra
from omegaconf import DictConfig
import os

cwd = os.getcwd()
config_path = Path(cwd) / "settings"


@hydra.main(
    version_base=None,
    config_path=str(config_path),
    config_name="training_config",
)
def run_pipeline(config: DictConfig):
    training_pipeline(config)


if __name__ == "__main__":
    run_pipeline()


# EOF
