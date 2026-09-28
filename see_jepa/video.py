"""Deterministic 16-frame sampling from user-supplied video bytes."""
from __future__ import annotations

import io

import numpy as np
import torch


def decode_video_bytes(payload: bytes, _temporary_dir: str, key: str,
                       num_frames: int, cache_frames: bool = False) -> torch.Tensor | None:
    """Uniformly sample RGB frames with PyAV; return (T,3,H,W) uint8 or None.

    The legacy call signature is retained so existing inference/cache entrypoints
    can use this implementation without a data-source dependency. `cache_frames`
    is intentionally unused: encoded latent shards provide the persistent cache.
    """
    del _temporary_dir, cache_frames
    import av

    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    try:
        with av.open(io.BytesIO(payload)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            total = stream.frames
            if total == 0:
                if stream.duration and stream.average_rate:
                    total = int(float(stream.duration * stream.time_base) * float(stream.average_rate))
                else:
                    total = 200
            indices = set(np.linspace(0, max(total - 1, 0), num_frames, dtype=int).tolist())
            frames = []
            for index, frame in enumerate(container.decode(video=0)):
                if index in indices:
                    rgb = frame.to_ndarray(format="rgb24")
                    frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
                if len(frames) >= num_frames:
                    break
        if not frames:
            raise ValueError("video contains no decodable frames")
        while len(frames) < num_frames:
            frames.append(frames[-1].clone())
        return torch.stack(frames[:num_frames])
    except Exception as error:
        print(f"Could not decode {key}: {error}")
        return None
