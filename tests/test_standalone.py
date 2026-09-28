"""Small CPU checks for adapter, cache, and generic local inputs."""
from __future__ import annotations

import io
import json
import queue
import tarfile
import tempfile
import unittest
from pathlib import Path

import torch

from see_jepa.adapter import build_adapter
from see_jepa.data import CACHE_SCHEMA, LatentShardDataset
from see_jepa.sources import iter_clips_parallel
from see_jepa.train_image_adapter import objective


class StandaloneTest(unittest.TestCase):
    def test_adapter_geometry_and_gradient(self):
        for kind in ("linear", "residual"):
            config = {"adapter": {"type": kind, "input_dim": 4, "hidden_dim": 8,
                                  "residual_blocks": 1, "dropout": 0.0},
                      "cosmos": {"latent_channels": 2}}
            adapter = build_adapter(config)
            features = torch.randn(2, 4, 1, 3, 3, requires_grad=True)
            output = adapter(features, (6, 6))
            self.assertEqual(tuple(output.shape), (2, 2, 6, 6))
            output.square().mean().backward()
            self.assertIsNotNone(features.grad)

    def test_latent_mse_does_not_decode(self):
        class NoDecode:
            def decode(self, _):
                raise AssertionError("Latent MSE must not use the image decoder")

        prediction = torch.ones(1, 2, 3, 3, requires_grad=True)
        loss, parts = objective(prediction, torch.zeros_like(prediction), None,
                                NoDecode(), None, {"loss": {"objective": "latent_mse"}})
        self.assertEqual(set(parts), {"latent_mse"})
        loss.backward()
        self.assertGreater(float(prediction.grad.abs().sum()), 0)

    def test_old_cache_schema_can_be_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = {"keys": ["example.mp4"],
                       "jepa_predicted": torch.zeros(1, 4, 1, 3, 3),
                       "cosmos_target": torch.ones(1, 2, 6, 6)}
            torch.save(payload, root / "latents-00000.pt")
            (root / "manifest.json").write_text(json.dumps({
                "metadata": {"schema": CACHE_SCHEMA}, "samples": 1,
                "shards": [{"file": "latents-00000.pt", "keys": ["example.mp4"]}],
            }))
            dataset = LatentShardDataset(root, shuffle=False, seed=42)
            self.assertEqual(next(iter(dataset))["key"], "example.mp4")

    def test_local_paired_tar_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "clips.tar"
            with tarfile.open(archive_path, "w") as archive:
                for name, payload in (
                    ("sample.json", b'{"clip_key":"my-clip"}'),
                    ("sample.mp4", b"example bytes"),
                ):
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))
            output, stop, thread = iter_clips_parallel(directory, {"my-clip"}, num_readers=1)
            self.assertEqual(output.get(timeout=5), ("my-clip", b"example bytes"))
            self.assertIsNone(output.get(timeout=5))
            stop.set()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
