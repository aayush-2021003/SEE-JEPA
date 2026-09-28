"""Download public pretrained model assets; no dataset is downloaded here."""
from __future__ import annotations

import argparse
import json
import os
import time

import requests

from see_jepa.common import atomic_json_dump, load_config, project_path


def download_url(url: str, destination) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(5):
        position = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={position}-"} if position else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                if position and response.status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            os.replace(partial, destination)
            return
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    vjepa = config["vjepa21"]
    dependency = project_path(vjepa["dependency_root"])
    if not (dependency / "app" / "vjepa_2_1" / "models").is_dir():
        raise FileNotFoundError(f"Clone the official V-JEPA 2 repository into {dependency}")
    vjepa_path = project_path(vjepa["checkpoint_path"])
    download_url(vjepa["checkpoint_url"], vjepa_path)

    from huggingface_hub import snapshot_download

    cosmos = config["cosmos"]
    cosmos_dir = project_path(cosmos["checkpoint_dir"])
    snapshot_download(
        repo_id=cosmos["model_id"],
        token=os.environ.get("HF_TOKEN") or os.environ.get("HF_ACCESS_TOKEN"),
        local_dir=str(cosmos_dir),
        allow_patterns=[cosmos["encoder_file"], cosmos["decoder_file"], "README.md"],
    )
    expected = [vjepa_path, cosmos_dir / cosmos["encoder_file"],
                cosmos_dir / cosmos["decoder_file"]]
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"Asset download incomplete: {missing}")
    summary = {"vjepa_checkpoint": str(vjepa_path), "cosmos_dir": str(cosmos_dir)}
    target = project_path(config["experiment"]["output_dir"]) / "asset_summary.json"
    atomic_json_dump(summary, target)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
