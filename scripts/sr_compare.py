"""Compare post-processing models on fixed SEE-JEPA frame-15 predictions.

This tool does not run V-JEPA or Cosmos. It prepares existing RGB predictions,
calls the official SR repositories, and creates per-example comparison grids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STRIPS = REPO_ROOT / "docs" / "inference_images"
SAMPLE_RE = re.compile(r"example_s\d{2}$")
PANEL_COUNT = 7
GT_INDEX = 1
ALEX_INDEX = 5
LORA_MODULES = (
    "to_k,to_q,to_v,to_out.0,conv,conv1,conv2,conv_shortcut,conv_out,"
    "proj_in,proj_out,ff.net.2,ff.net.0.proj"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return image.convert("RGB")


def crop_strip_panel(image: Image.Image, index: int, header_px: int, inset_px: int) -> Image.Image:
    if not 0 <= index < PANEL_COUNT:
        raise ValueError(f"panel index must be in 0..{PANEL_COUNT - 1}")
    width, height = image.size
    if width < PANEL_COUNT * 32 or not 0 <= header_px < height - 32:
        raise ValueError(f"Unexpected strip geometry: {image.size}, header={header_px}")
    left = round(index * width / PANEL_COUNT) + inset_px
    right = round((index + 1) * width / PANEL_COUNT) - inset_px
    if right <= left:
        raise ValueError("Panel inset is too large")
    return image.crop((left, header_px, right, height))


def prepare(args: argparse.Namespace) -> None:
    source_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Experiment already prepared: {manifest_path}")
    strips = sorted(source_dir.glob("example_s*.jpeg"))
    if not strips:
        raise FileNotFoundError(f"No example_s*.jpeg files in {source_dir}")
    if args.count < 1 or args.count > len(strips):
        raise ValueError(f"--count must be between 1 and {len(strips)}")
    selected = sorted(random.Random(args.seed).sample(strips, args.count))
    pred_dir = output_dir / "input" / "predicted_alex"
    gt_dir = output_dir / "input" / "ground_truth"
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for strip_path in selected:
        if not SAMPLE_RE.fullmatch(strip_path.stem):
            raise ValueError(f"Unexpected sample filename: {strip_path.name}")
        strip = load_rgb(strip_path)
        gt = crop_strip_panel(strip, GT_INDEX, args.header_px, args.inset_px)
        prediction = crop_strip_panel(strip, ALEX_INDEX, args.header_px, args.inset_px)
        if gt.size != prediction.size:
            raise ValueError(f"Ground truth/prediction crop mismatch: {strip_path}")
        gt.save(gt_dir / f"{strip_path.stem}.png")
        prediction.save(pred_dir / f"{strip_path.stem}.png")
        records.append({
            "id": strip_path.stem,
            "source": str(strip_path),
            "source_sha256": sha256_file(strip_path),
            "source_size": list(strip.size),
            "crop_size": list(prediction.size),
        })
    manifest = {
        "description": "Post-processing of JPEG seven-panel SEE-JEPA strips; not native model output",
        "seed": args.seed,
        "count": args.count,
        "header_px": args.header_px,
        "inset_px": args.inset_px,
        "prediction_panel_index_zero_based": ALEX_INDEX,
        "ground_truth_panel_index_zero_based": GT_INDEX,
        "examples": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(records)} samples in {output_dir}")
    print("These JPEG crops are for a qualitative pilot, not paper-comparable metrics.")


def read_manifest(output_dir: Path) -> dict:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run prepare first: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    examples = manifest.get("examples", [])
    if not examples or any(not SAMPLE_RE.fullmatch(item.get("id", "")) for item in examples):
        raise ValueError(f"Invalid manifest: {manifest_path}")
    for item in examples:
        if not (output_dir / "input" / "predicted_alex" / f"{item['id']}.png").is_file():
            raise FileNotFoundError(f"Missing prepared prediction: {item['id']}")
    return manifest


def run_external(command: list[str], repo: Path) -> None:
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=repo, check=True)


def verify_outputs(paths: list[Path], model: str) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"{model} did not produce {len(missing)} expected images: {missing[:3]}")


def run_realesrgan(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    manifest = read_manifest(output_dir)
    repo = args.repo.resolve()
    script = repo / "inference_realesrgan.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    dest = output_dir / "realesrgan_x2"
    dest.mkdir(parents=True, exist_ok=True)
    run_external([
        args.python, str(script), "-n", "RealESRGAN_x2plus",
        "-i", str(output_dir / "input" / "predicted_alex"),
        "-o", str(dest), "--outscale", "2", "--tile", str(args.tile),
        "--suffix", "sr2", "--ext", "png",
    ], repo)
    verify_outputs([dest / f"{e['id']}_sr2.png" for e in manifest["examples"]], "Real-ESRGAN")
    print(f"Real-ESRGAN outputs: {dest}")


def run_swinir(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    manifest = read_manifest(output_dir)
    repo = args.repo.resolve()
    script = repo / "main_test_swinir.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    model_path = repo / "model_zoo" / "swinir" / (
        "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"
    )
    run_external([
        args.python, str(script), "--task", "real_sr", "--scale", "4",
        "--model_path", str(model_path),
        "--folder_lq", str(output_dir / "input" / "predicted_alex"),
        "--tile", str(args.tile), "--tile_overlap", "32",
    ], repo)
    produced = repo / "results" / "swinir_real_sr_x4"
    expected = [produced / f"{e['id']}_SwinIR.png" for e in manifest["examples"]]
    verify_outputs(expected, "SwinIR")
    dest = output_dir / "swinir_x4"
    dest.mkdir(parents=True, exist_ok=True)
    for path in expected:
        shutil.copy2(path, dest / path.name)
    print(f"SwinIR outputs: {dest}")


def run_hypir(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    manifest = read_manifest(output_dir)
    repo = args.repo.resolve()
    script = repo / "test.py"
    weight_path = args.weight_path.resolve()
    if not script.is_file() or not weight_path.is_file():
        raise FileNotFoundError(f"Need {script} and {weight_path}")
    dest = output_dir / "hypir_x4"
    run_external([
        args.python, str(script),
        "--base_model_type", "sd2", "--base_model_path", args.base_model,
        "--model_t", "200", "--coeff_t", "200", "--lora_rank", "256",
        "--lora_modules", LORA_MODULES, "--weight_path", str(weight_path),
        "--patch_size", str(args.patch_size), "--stride", str(args.stride),
        "--lq_dir", str(output_dir / "input" / "predicted_alex"),
        "--scale_by", "factor", "--upscale", "4", "--captioner", "empty",
        "--output_dir", str(dest), "--seed", str(args.seed), "--device", "cuda",
    ], repo)
    verify_outputs([dest / "result" / f"{e['id']}.png" for e in manifest["examples"]], "HYPIR")
    print(f"HYPIR outputs: {dest / 'result'}")


def display_image(path: Path, size: tuple[int, int]) -> Image.Image:
    image = load_rgb(path)
    expected_ratio = size[0] / size[1]
    actual_ratio = image.width / image.height
    if abs(actual_ratio - expected_ratio) > 0.03:
        raise ValueError(f"Unexpected aspect ratio for {path}: {image.size}")
    return image.resize(size, Image.Resampling.LANCZOS)


def draw_label(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, label: str,
               font: ImageFont.ImageFont) -> None:
    bounds = draw.textbbox((0, 0), label, font=font)
    text_width = bounds[2] - bounds[0]
    draw.text((x + max(4, (width - text_width) // 2), y + 9), label,
              fill=(245, 245, 245), font=font)


def build_panel(example_id: str, output_dir: Path) -> Image.Image:
    base = output_dir / "input"
    prediction = load_rgb(base / "predicted_alex" / f"{example_id}.png")
    gt = load_rgb(base / "ground_truth" / f"{example_id}.png")
    if gt.size != prediction.size:
        raise ValueError(f"Crop size mismatch for {example_id}")
    target = (prediction.width * 2, prediction.height * 2)
    images = [
        prediction.resize(target, Image.Resampling.NEAREST),
        prediction.resize(target, Image.Resampling.BICUBIC),
        display_image(output_dir / "realesrgan_x2" / f"{example_id}_sr2.png", target),
        display_image(output_dir / "swinir_x4" / f"{example_id}_SwinIR.png", target),
        display_image(output_dir / "hypir_x4" / "result" / f"{example_id}.png", target),
        gt.resize(target, Image.Resampling.BICUBIC),
    ]
    labels = [
        "Original (nearest display)", "Bicubic 2x", "Real-ESRGAN 2x",
        "SwinIR real 4x -> 2x", "HYPIR 4x -> 2x", "Ground truth (bicubic display)",
    ]
    gap, heading, cell_header, footer = 8, 42, 36, 46
    cell_w, cell_h = target
    canvas = Image.new("RGB", (3 * cell_w + 4 * gap,
                               2 * (cell_h + cell_header) + 3 * gap + heading + footer),
                       (24, 27, 31))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((gap, 12), f"SEE-JEPA SR pilot | {example_id}", fill="white", font=font)
    for index, (label, image) in enumerate(zip(labels, images)):
        row, col = divmod(index, 3)
        x = gap + col * (cell_w + gap)
        y = heading + gap + row * (cell_h + cell_header + gap)
        draw.rectangle((x, y, x + cell_w - 1, y + cell_h + cell_header - 1),
                       fill=(10, 12, 15))
        draw_label(draw, x, y, cell_w, label, font)
        canvas.paste(image, (x, y + cell_header))
    draw.text((gap, canvas.height - footer + 12),
              "Source: compressed seven-panel JPEG; visual pilot only, not paper-comparable metrics.",
              fill=(210, 210, 210), font=font)
    return canvas


def assemble(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    manifest = read_manifest(output_dir)
    dest = output_dir / "panels"
    dest.mkdir(parents=True, exist_ok=True)
    for item in manifest["examples"]:
        panel = build_panel(item["id"], output_dir)
        panel.save(dest / f"{item['id']}_sr_comparison.png")
    print(f"Created {len(manifest['examples'])} comparison panels in {dest}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Choose fixed samples and crop seven-panel JPEGs")
    prep.add_argument("--input-dir", type=Path, default=DEFAULT_STRIPS)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--count", type=int, default=20)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--header-px", type=int, default=24)
    prep.add_argument("--inset-px", type=int, default=3)
    prep.set_defaults(func=prepare)

    for name, function in (("run-realesrgan", run_realesrgan),
                           ("run-swinir", run_swinir), ("run-hypir", run_hypir)):
        stage = sub.add_parser(name)
        stage.add_argument("--output-dir", type=Path, required=True)
        stage.add_argument("--repo", type=Path, required=True)
        stage.add_argument("--python", default="python", help="Python executable in that model's environment")
        if name in ("run-realesrgan", "run-swinir"):
            stage.add_argument("--tile", type=int, default=128 if name == "run-swinir" else 256)
        if name == "run-hypir":
            stage.add_argument("--weight-path", type=Path, required=True)
            stage.add_argument("--base-model", default="stabilityai/stable-diffusion-2-1-base")
            stage.add_argument("--patch-size", type=int, default=512)
            stage.add_argument("--stride", type=int, default=256)
            stage.add_argument("--seed", type=int, default=231)
        stage.set_defaults(func=function)

    panel = sub.add_parser("assemble", help="Build one six-view comparison panel per example")
    panel.add_argument("--output-dir", type=Path, required=True)
    panel.set_defaults(func=assemble)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
