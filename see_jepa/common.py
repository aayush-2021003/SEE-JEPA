"""Configuration, preprocessing, and checkpoint utilities for SEE-JEPA."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SECTIONS = {
    "experiment", "data", "vjepa21", "cosmos", "adapter",
    "training", "loss", "tracking", "huggingface",
}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    with config_path.open() as handle:
        config = yaml.safe_load(handle)
    missing = REQUIRED_SECTIONS - set(config)
    if missing:
        raise KeyError(f"Missing configuration sections: {sorted(missing)}")
    # These overrides keep machine-specific paths and accounts out of Git.
    overrides = (
        ("SEE_JEPA_CACHE_ROOT", "data", "cache_root"),
        ("SEE_JEPA_DATA_ROOT", "data", "local_root"),
        ("SEE_JEPA_INIT_CHECKPOINT", "training", "init_adapter_checkpoint"),
        ("WANDB_ENTITY", "tracking", "wandb_entity"),
        ("WANDB_PROJECT", "tracking", "wandb_project"),
        ("HF_REPO_ID", "huggingface", "repo_id"),
    )
    for variable, section, key in overrides:
        if os.environ.get(variable):
            config[section][key] = os.environ[variable]
    if os.environ.get("SEE_JEPA_HF_PUSH") == "1":
        if not config["huggingface"].get("repo_id"):
            raise ValueError("Set HF_REPO_ID before SEE_JEPA_HF_PUSH=1")
        config["huggingface"].update(
            push_best=True, push_latest=True, push_every_epoch=True
        )
    config["_config_path"] = str(config_path)
    return config


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def require_secret(name: str, aliases: tuple[str, ...] = ()) -> str:
    for key in (name, *aliases):
        value = os.environ.get(key)
        if value:
            return value
    raise RuntimeError(f"Set one of these environment variables: {', '.join((name, *aliases))}")


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and NVIDIA GPU are required")
    return torch.device("cuda")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json_dump(value: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def atomic_torch_save(value: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, target)


def checkpoint_fingerprint(path: str | Path) -> str:
    stat = Path(path).stat()
    identity = f"{stat.st_size}:{stat.st_mtime_ns}".encode()
    return hashlib.sha256(identity).hexdigest()[:16]


def resize_center_crop_uint8(frames: torch.Tensor, crop: int) -> torch.Tensor:
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected RGB frames (T,3,H,W); got {tuple(frames.shape)}")
    height, width = frames.shape[-2:]
    scale = crop / min(height, width)
    size = (round(height * scale), round(width * scale))
    resized = F.interpolate(frames.float(), size=size, mode="bilinear", align_corners=False,
                            antialias=True)
    top, left = (size[0] - crop) // 2, (size[1] - crop) // 2
    return resized[:, :, top:top + crop, left:left + crop].round().clamp(0, 255).to(torch.uint8)


def imagenet_normalize(frames: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (frames.float() / 255.0 - mean) / std


def volume_from_tokens(tokens: torch.Tensor, temporal_slots: int,
                       spatial_height: int, spatial_width: int) -> torch.Tensor:
    batch, count, channels = tokens.shape
    expected = temporal_slots * spatial_height * spatial_width
    if count != expected:
        raise ValueError(f"Expected {expected} tokens, got {count}")
    return tokens.reshape(batch, temporal_slots, spatial_height, spatial_width, channels).permute(
        0, 4, 1, 2, 3).contiguous()
