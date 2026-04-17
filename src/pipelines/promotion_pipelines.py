# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


import mlflow
from prefect import task, flow, get_run_logger


@task
def get_candidates(client, model_name, promotion_status="candidate"):
    candidates = client.search_model_versions(
        f"name='{model_name}' and tags.promotion_status='{promotion_status}'"
    )
    return candidates


@task
def get_best_candidate(client, candidates):
    if not candidates:
        return None

    best_candidate = None
    best_acc = -1

    for c in candidates:
        run = client.get_run(c.run_id)
        acc = float(run.data.metrics.get("test_accuracy", 0.0))
        if acc > best_acc:
            best_acc = acc
            best_candidate = c
    return best_candidate


@task
def get_champion(client, model_name):
    try:
        return client.get_model_version_by_alias(
            name=model_name,
            alias="champion",
        )
    except Exception:
        return None


@task
def to_promote(client, candidate, champion):
    if champion is None:
        return True

    candidate_run = client.get_run(candidate.run_id)
    champion_run = client.get_run(champion.run_id)

    candidate_acc = float(candidate_run.data.metrics.get("test_accuracy", 0.0))
    champion_acc = float(champion_run.data.metrics.get("test_accuracy", 0.0))

    return candidate_acc > champion_acc


@task
def promote_candidate(client, candidate, model_name):
    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=candidate.version,
    )
    client.set_model_version_tag(
        name=model_name,
        version=candidate.version,
        key="promotion_status",
        value="promoted",
    )


@flow(name="model-promotion-pipeline")
def promotion_pipeline(config):
    mlflow.set_tracking_uri(config.mlflow.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow.mlflow_experiment_name)
    client = mlflow.tracking.MlflowClient()

    candidates = get_candidates(client, config.mlflow.registry.registered_model_name)
    candidate = get_best_candidate(client, candidates)
    if candidate is None:
        get_run_logger().info("No candidates found for promotion.")
        return

    champion = get_champion(client, config.mlflow.registry.registered_model_name)

    if to_promote(client, candidate, champion):
        promote_candidate(
            client, candidate, config.mlflow.registry.registered_model_name
        )
        get_run_logger().info(
            f"Promoted model version {candidate.version} to champion."
        )
    else:
        get_run_logger().info(
            "Candidate did not outperform champion. No promotion performed."
        )


import hydra
from omegaconf import DictConfig
import os
from pathlib import Path

cwd = os.getcwd()
config_path = Path(cwd) / "settings"


@hydra.main(
    version_base=None,
    config_path=str(config_path),
    config_name="training_config",
)
def run_pipeline(config: DictConfig):
    promotion_pipeline(config)


if __name__ == "__main__":
    run_pipeline()


# EOF
