# SEE-JEPA

An adapter readout from **frozen, causally predicted V-JEPA 2.1 features** to a
**frozen Cosmos continuous-image latent and decoder**. Fourteen frames are
observed; V-JEPA predicts its shortest native unit (the joint 15–16 tubelet);
the adapter is supervised against the Cosmos encoding of **frame 15 only**.
Only the adapter is updated.

This repository has fresh history and contains the readout, cache, training,
evaluation, and inference implementation. It does **not** contain any video
corpus, pretrained weights, cached features, private access credentials, or
copies of upstream model implementations. The exact data provenance and access
terms for any reported experiment must be disclosed in the accompanying paper
or supplement; this generic public loader does not itself confer data rights.

## What is included

| Component | Location |
|---|---|
| Residual adapter and affine linear baseline | `see_jepa/adapter.py` |
| Frozen V-JEPA predictor and Cosmos-CI interface | `see_jepa/world_model.py`, `see_jepa/models.py` |
| Legacy-compatible predicted-feature cache format | `see_jepa/data.py`, `see_jepa/prepare_latents.py` |
| Latent MSE and image-loss training, evaluation, W&B/HF hooks | `see_jepa/train_image_adapter.py`, `see_jepa/tracking.py` |
| Earlier latent L1 + cosine objective and overfit diagnostic | `see_jepa/train_adapter.py` |
| Single-video qualitative inference | `see_jepa/infer.py` |
| Local video/TAR input and deterministic PyAV decoding | `see_jepa/sources.py`, `see_jepa/video.py` |

The cached tensor keys and adapter parameter names are preserved, so existing
latent shards and adapter checkpoints can be used **without publishing them**.
No source-video split is invented by this repository: supply source-disjoint
train/validation/test partitions yourself. Check that no source video appears
in more than one split before citing test metrics.

## Environment on an NVIDIA GPU host

Use the CUDA wheel URL appropriate for the host driver and PyTorch release;
do not use a CPU-only PyTorch wheel. For example, after selecting a supported
CUDA build from the official PyTorch installer:

```bash
conda create -n see-jepa python=3.11 -y
conda activate see-jepa
python -m pip install torch torchvision --index-url <PYTORCH_CUDA_WHEEL_INDEX>
python -m pip install -r requirements.txt
bash scripts/setup_official_models.sh
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

If the official V-JEPA attention code produces a Q/K/V dtype mismatch in your
CUDA environment, inspect its revision and run
`python scripts/patch_vjepa_attention.py`. This changes only the ignored
external checkout and fails if the expected attention block is absent.

The V-JEPA and Cosmos weights are fetched separately, subject to their
respective upstream access terms. Set credentials in the shell, not in YAML:

```bash
export HF_TOKEN='<your Hugging Face token>'
export WANDB_API_KEY='<your W&B API key>'
export WANDB_ENTITY='<your entity>'
export WANDB_PROJECT='SEE-JEPA'
# Only if uploading adapter checkpoints:
export HF_REPO_ID='<your account>/<your model repository>'
export SEE_JEPA_HF_PUSH=1
```

For local testing without external logging, pass `--no-wandb` and
`--no-hf-push` where supported. The default configs disable HF upload, while
all local best/latest checkpoint saves remain enabled.
Setting `SEE_JEPA_HF_PUSH=1` enables best, latest, and per-epoch uploads;
do this only for a model repository whose visibility and metadata you have checked.

## Use an existing latent cache

The cache must have `train/`, `val/`, and `test/` directories, each with a
`manifest.json` and referenced `.pt` shards. The 75K configs expect
60,000/7,500/7,500 samples; use `configs/mse_10k.yaml` for its separate
9,000/500/500 split. Set the location without altering a tracked YAML:

```bash
export SEE_JEPA_CACHE_ROOT='/absolute/path/to/existing/frame15/cache'
CONFIG=configs/mse_75k.yaml
bash scripts/run.sh validate "$CONFIG" --require-cache
bash scripts/run.sh train "$CONFIG" --no-hf-push
```

The 75K linear control uses the **same** cache/splits and the same latent MSE:

```bash
bash scripts/run.sh train configs/linear_75k.yaml --no-hf-push
```

For warm-start image-loss fine-tuning, point at an existing MSE adapter best
checkpoint, then choose either image objective:

```bash
export SEE_JEPA_INIT_CHECKPOINT='/absolute/path/to/adapter_best.pt'
bash scripts/run.sh train configs/image_finetune_75k.yaml --no-hf-push
# Alternative: 0.1 latent MSE + 10 RGB MSE + VGG LPIPS
bash scripts/run.sh train configs/vgg_anchor_75k.yaml --no-hf-push
```

Before a real run, inspect `data.cache_root`, dataset counts, training
hyperparameters, and `experiment.output_dir`. The old checkpoint's cache path
need not match this repo's path, but **sample identities and model geometry
must match**. Warm-start loads adapter weights only, not optimizer state.

W&B stores step/epoch validation metrics, previews when enabled, curves, and
result metadata. Local checkpoints are under each config's `output_dir`:
`adapter_best.pt`, `adapter_latest.pt`, and, when enabled, per-epoch files.
After training, `test_metrics.json` reports held-out frame-15 latent MSE,
RGB MSE, PSNR, and LPIPS. Only an explicitly configured `HF_REPO_ID` plus
enabled `huggingface.push_*` flags uploads checkpoints; verify the destination
is private if the checkpoint or metadata are not releasable.

## Build a cache from authorized local videos

Provide already-separated `train/`, `val/`, `test/` directories under
`SEE_JEPA_DATA_ROOT`, each containing MP4 files. For MP4s, create manifests:

```bash
export SEE_JEPA_DATA_ROOT='/absolute/path/to/source_videos'
python -m see_jepa.make_manifests --data-root "$SEE_JEPA_DATA_ROOT"
bash scripts/run.sh assets configs/mse_75k.yaml
bash scripts/run.sh cache configs/mse_75k.yaml --no-wandb
```

The cache step also accepts locally stored TAR shards containing paired
`.mp4` and `.json` members and pre-existing `{split}.json` manifests with
`clip_keys`. No remote corpus downloader is included. A 16-frame uniform
PyAV sample is center-cropped to 384 px. The training cache stores frozen
predicted V-JEPA features and Cosmos frame-15 targets; evaluation caches also
store true future features and RGB diagnostics. Set `data.train_samples`,
`val_samples`, and `test_samples` to the actual split sizes in a local config
copy. Do not mix caches made with different video decoders or model weights.

## Inference on a held-out full clip

```bash
bash scripts/run.sh infer configs/mse_75k.yaml \
  --input-video /path/to/16-frame-or-longer.mp4 \
  --adapter-checkpoint /path/to/adapter_best.pt --no-wandb
```

This diagnostic command uses the full clip only to render ground truth,
Cosmos reconstruction, and true-feature reference panels. The **predicted
readout path** sees only frames 1–14. Do not present diagnostic panels as
causal predictions.

## Verification and limitations

```bash
python -m compileall -q see_jepa tests
python -m unittest discover -s tests -v
```

The CPU tests cover cache format, adapter geometry, loss gradients, and
checkpoint-upload naming. Full GPU caching, Cosmos-decoder backpropagation,
and multi-epoch training still require an NVIDIA host with downloaded assets.
Official upstream source and checkpoint revisions should be recorded alongside
any reported numerical experiment.

The earlier encoder-specific prototype and the separate pretrained image-head
study are deliberately not bundled here: they depend on additional upstream
code or checkpoints. This repository covers the single-frame latent-readout
family and its direct controls/fine-tunes, not every historical prototype.
