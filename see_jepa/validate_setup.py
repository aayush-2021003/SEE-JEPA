"""Offline, fail-fast checks for the standalone experiment."""
from __future__ import annotations

import argparse
import importlib.util
import json

import torch

from see_jepa.adapter import build_adapter
from see_jepa.common import load_config, project_path
from see_jepa.data import CACHE_SCHEMA
from see_jepa.models import validate_model_geometry


def cache_status(config: dict, required: bool) -> dict:
    root = project_path(config["data"]["cache_root"])
    report = {}
    for split in ("train", "val", "test"):
        expected = int(config["data"].get(f"{split}_samples", 0))
        if expected == 0:
            continue
        manifest_path = root / split / "manifest.json"
        if not manifest_path.is_file():
            if required:
                raise FileNotFoundError(manifest_path)
            report[split] = "not built"
            continue
        manifest = json.loads(manifest_path.read_text())
        metadata = manifest.get("metadata", {})
        if metadata.get("schema") != CACHE_SCHEMA:
            raise RuntimeError(f"Unsupported cache schema: {manifest_path}")
        if int(manifest["samples"]) != expected:
            raise RuntimeError(f"{split} has {manifest['samples']} clips; expected {expected}")
        if metadata.get("target_frame_number") != 15 or not metadata.get("contains_jepa_predicted"):
            raise RuntimeError(f"{split} is not a predicted-feature frame-15 cache")
        if split != "train" and not metadata.get("contains_target_rgb"):
            raise RuntimeError(f"{split} is missing evaluation RGB targets")
        if split != "train" and not metadata.get("contains_jepa_target"):
            raise RuntimeError(f"{split} is missing reference future features")
        if split != "train" and not metadata.get("contains_previous_rgb"):
            raise RuntimeError(f"{split} is missing the previous-frame diagnostic")
        if config["tracking"].get("log_validation_media") and split != "train":
            preview = manifest_path.parent / "preview.pt"
            if not preview.is_file():
                raise FileNotFoundError(preview)
        missing = [row["file"] for row in manifest["shards"]
                   if not (manifest_path.parent / row["file"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{split} is missing shards: {missing[:3]}")
        report[split] = {"samples": expected, "shards": len(manifest["shards"])}
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--require-assets", action="store_true")
    parser.add_argument("--require-cache", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    validate_model_geometry(config)
    model = build_adapter(config)
    grid = config["data"]["crop_size"] // config["vjepa21"]["patch_size"]
    target = config["data"]["crop_size"] // config["cosmos"]["spatial_compression"]
    with torch.no_grad():
        shape = tuple(model(torch.zeros(1, config["adapter"]["input_dim"], 1, grid, grid),
                            (target, target)).shape)
    expected_shape = (1, config["cosmos"]["latent_channels"], target, target)
    if shape != expected_shape:
        raise RuntimeError(f"Adapter shape {shape} != {expected_shape}")
    cosmos = config["cosmos"]
    assets = {
        "vjepa_checkpoint": project_path(config["vjepa21"]["checkpoint_path"]).is_file(),
        "vjepa_source": (project_path(config["vjepa21"]["dependency_root"])
                         / "app" / "vjepa_2_1" / "models").is_dir(),
        "cosmos_encoder": (project_path(cosmos["checkpoint_dir"]) / cosmos["encoder_file"]).is_file(),
        "cosmos_decoder": (project_path(cosmos["checkpoint_dir"]) / cosmos["decoder_file"]).is_file(),
    }
    if args.require_assets and not all(assets.values()):
        raise RuntimeError(f"Missing model assets: {assets}")
    dependencies = {name: importlib.util.find_spec(name) is not None
                    for name in ("torch", "yaml", "av", "cosmos_tokenizer", "lpips", "wandb")}
    report = {"adapter_parameters": sum(p.numel() for p in model.parameters()),
              "adapter_shape": shape, "assets": assets, "dependencies": dependencies,
              "cache": cache_status(config, args.require_cache),
              "cuda": torch.cuda.is_available()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
