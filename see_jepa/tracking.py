"""W&B tracking and Hugging Face publication for the single-frame adapter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from see_jepa.common import require_secret


def start_wandb(config: dict, job_type: str, run_name: str | None = None):
    import wandb

    wandb.login(key=require_secret("WANDB_API_KEY"))
    tracking = config["tracking"]
    return wandb.init(
        entity=tracking.get("wandb_entity") or None,
        project=tracking.get("wandb_project") or "SEE-JEPA",
        name=run_name,
        job_type=job_type,
        config={key: value for key, value in config.items() if not key.startswith("_")},
        reinit="finish_previous",
    )


def log_file_artifact(run, name: str, artifact_type: str, paths: list[Path]) -> None:
    import wandb

    artifact = wandb.Artifact(name=name, type=artifact_type)
    for path in paths:
        if Path(path).is_file():
            artifact.add_file(str(path), name=Path(path).name)
    run.log_artifact(artifact)


def push_checkpoint_to_hub(
    config: dict, checkpoint: Path, metrics: dict[str, Any], alias: str
) -> str:
    from huggingface_hub import HfApi

    hub = config["huggingface"]
    if not hub.get("repo_id"):
        raise ValueError("Set HF_REPO_ID before enabling checkpoint upload")
    token = require_secret("HF_TOKEN", aliases=("HF_ACCESS_TOKEN",))
    api = HfApi(token=token)
    api.create_repo(
        repo_id=hub["repo_id"], repo_type="model", private=hub["private"], exist_ok=True
    )
    remote = f"checkpoints/{alias}.pt"
    api.upload_file(
        path_or_fileobj=str(checkpoint),
        path_in_repo=remote,
        repo_id=hub["repo_id"],
        repo_type="model",
        commit_message=f"Update {alias} V-JEPA 2.1-to-Cosmos-CI adapter",
    )
    metrics_path = checkpoint.parent / f"{alias}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    api.upload_file(
        path_or_fileobj=str(metrics_path),
        path_in_repo=f"metrics/{alias}.json",
        repo_id=hub["repo_id"],
        repo_type="model",
        commit_message=f"Update {alias} validation metrics",
    )
    card = checkpoint.parent / "README_huggingface.md"
    objective = config["loss"].get("objective")
    if objective == "latent_mse":
        loss_description = "latent MSE only. "
    elif objective == "latent_mse_rgb_lpips":
        loss_description = (
            f"latent MSE ({config['loss']['latent_mse']}), "
            f"RGB MSE ({config['loss']['rgb_mse']}) and "
            f"{config['loss'].get('perceptual_backbone', 'alex')}-LPIPS "
            f"({config['loss']['perceptual']}). "
        )
    else:
        loss_description = (
            f"latent L1 ({config['loss']['latent_l1']}) plus cosine ({config['loss']['latent_cosine']}), "
            f"RGB MSE ({config['loss'].get('rgb_mse', 0)}) and LPIPS ({config['loss'].get('perceptual', 0)}). "
        )
    card.write_text(
        "---\n"
        "library_name: pytorch\n"
        "pipeline_tag: video-to-image\n"
        "tags:\n- v-jepa-2.1\n- cosmos-tokenizer\n- world-models\n---\n\n"
        "# V-JEPA 2.1 predicted tubelet to Cosmos-CI frame adapter\n\n"
        "Frames 1-14 are observed. Frozen V-JEPA 2.1 predicts one joint tubelet "
        "covering frames 15-16. This adapter reads that predicted tubelet and maps "
        "it to the frozen Cosmos-CI8x8 latent of frame 15 only. Training uses "
        f"{loss_description}"
        f"Reported LPIPS uses the {config['loss'].get('evaluation_perceptual_backbone', config['loss'].get('perceptual_backbone', 'alex'))} backbone. "
        "This is a single-frame readout, not a change "
        "to V-JEPA's native two-frame tubelet size. Upstream weights are excluded.\n\n"
        f"- V-JEPA checkpoint: `{config['vjepa21']['checkpoint_url']}`\n"
        f"- Cosmos image tokenizer: `{config['cosmos']['model_id']}`\n"
        f"- Initial adapter: `{config.get('training', {}).get('init_adapter_repo_id', 'not applicable')}`\n"
        f"- Metrics: `metrics/{alias}.json`\n"
    )
    api.upload_file(
        path_or_fileobj=str(card),
        path_in_repo="README.md",
        repo_id=hub["repo_id"],
        repo_type="model",
        commit_message="Update model card",
    )
    api.upload_file(
        path_or_fileobj=config["_config_path"],
        path_in_repo="config.yaml",
        repo_id=hub["repo_id"],
        repo_type="model",
        commit_message="Update reproducible config",
    )
    return f"https://huggingface.co/{hub['repo_id']}/blob/main/{remote}"


__all__ = ["log_file_artifact", "push_checkpoint_to_hub", "start_wandb"]
