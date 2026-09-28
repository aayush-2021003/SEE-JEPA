"""Read local MP4 files or paired MP4/JSON TARs without a hosted dataset."""
from __future__ import annotations

import json
import queue
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _member_key(member_name: str, metadata: dict) -> str:
    if metadata.get("clip_key"):
        return str(metadata["clip_key"])
    if all(metadata.get(field) for field in ("section", "video_id", "source_file")):
        return "/".join(str(metadata[field]) for field in ("section", "video_id", "source_file"))
    return member_name


def _read_tar(path: Path, wanted: set[str], output: queue.Queue,
              stop: threading.Event) -> None:
    with tarfile.open(path, "r:*") as archive:
        members = {member.name: member for member in archive if member.isfile()}
        for name, member in members.items():
            if stop.is_set():
                return
            if not name.lower().endswith(".mp4"):
                continue
            sidecar = members.get(name[:-4] + ".json")
            metadata = json.loads(archive.extractfile(sidecar).read()) if sidecar else {}
            key = _member_key(name, metadata)
            if not wanted or key in wanted:
                payload = archive.extractfile(member).read()
                if payload:
                    output.put((key, payload))


def _read_file(path: Path, root: Path, wanted: set[str], output: queue.Queue,
               stop: threading.Event) -> None:
    if stop.is_set():
        return
    key = str(path.relative_to(root))
    if not wanted or key in wanted:
        output.put((key, path.read_bytes()))


def iter_clips_parallel(local_data: str, subset_keys: set[str] | None = None,
                        num_readers: int = 8, max_queue: int = 32):
    """Return (queue, stop_event, reader_thread) for local videos or TAR shards."""
    root = Path(local_data)
    if not root.is_dir():
        raise FileNotFoundError(root)
    wanted = set(subset_keys or ())
    archives = sorted(root.rglob("*.tar"))
    videos = [] if archives else sorted(root.rglob("*.mp4"))
    if not archives and not videos:
        raise FileNotFoundError(f"No TAR or MP4 files under {root}")
    output: queue.Queue = queue.Queue(maxsize=max_queue)
    stop = threading.Event()

    def read_all() -> None:
        try:
            with ThreadPoolExecutor(max_workers=max(1, num_readers)) as pool:
                futures = [pool.submit(_read_tar, path, wanted, output, stop)
                           for path in archives]
                futures += [pool.submit(_read_file, path, root, wanted, output, stop)
                            for path in videos]
                for future in futures:
                    future.result()
        finally:
            output.put(None)

    reader = threading.Thread(target=read_all, daemon=True)
    reader.start()
    return output, stop, reader
