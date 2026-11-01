"""CPU checks for the RGB-only SR comparison pipeline."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sr_compare.py"
SPEC = importlib.util.spec_from_file_location("sr_compare", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
sr_compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sr_compare)


class SRCompareTests(unittest.TestCase):
    def test_prepare_crops_correct_panels_and_records_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "strips"
            source.mkdir()
            strip = Image.new("RGB", (700, 130), "black")
            for index in range(7):
                strip.paste(Image.new("RGB", (100, 130), (index * 30, 0, 0)),
                            (index * 100, 0))
            strip.save(source / "example_s01.jpeg", quality=100, subsampling=0)

            output = root / "output"
            sr_compare.prepare(Namespace(input_dir=source, output_dir=output,
                                         count=1, seed=42, header_px=24, inset_px=3))
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["count"], 1)
            self.assertEqual(manifest["examples"][0]["crop_size"], [94, 106])
            pred = sr_compare.load_rgb(output / "input/predicted_alex/example_s01.png")
            gt = sr_compare.load_rgb(output / "input/ground_truth/example_s01.png")
            self.assertAlmostEqual(pred.getpixel((50, 50))[0], 150, delta=3)
            self.assertAlmostEqual(gt.getpixel((50, 50))[0], 30, delta=3)

            for directory, suffix, scale in (
                ("realesrgan_x2", "_sr2", 2),
                ("swinir_x4", "_SwinIR", 4),
                ("hypir_x4/result", "", 4),
            ):
                path = output / directory / f"example_s01{suffix}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                pred.resize((pred.width * scale, pred.height * scale)).save(path)
            sr_compare.assemble(Namespace(output_dir=output))
            panel = sr_compare.load_rgb(output / "panels/example_s01_sr_comparison.png")
            self.assertGreater(panel.width, 3 * pred.width * 2)
            self.assertGreater(panel.height, 2 * pred.height * 2)

    def test_rejects_wrong_sr_aspect_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.png"
            Image.new("RGB", (100, 100)).save(path)
            with self.assertRaises(ValueError):
                sr_compare.display_image(path, (200, 100))


if __name__ == "__main__":
    unittest.main()
