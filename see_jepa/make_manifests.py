"""Create split manifests for user-provided, already-separated local MP4 files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from see_jepa.common import atomic_json_dump


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    root = Path(args.data_root)
    seen = set()
    for split in ("train", "val", "test"):
        directory = root / split
        if not directory.is_dir():
            continue
        keys = sorted(str(path.relative_to(directory)) for path in directory.rglob("*.mp4"))
        if not keys:
            raise RuntimeError(f"No MP4 files under {directory}")
        if seen.intersection(keys):
            raise RuntimeError("The same relative clip filename appears in two splits")
        seen.update(keys)
        atomic_json_dump({"clip_keys": keys}, directory / f"{split}.json")
        print(json.dumps({"split": split, "clips": len(keys)}))


if __name__ == "__main__":
    main()
