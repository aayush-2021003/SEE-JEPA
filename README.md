# SEE-JEPA: Seeing a Predicted Future Frame in V-JEPA Features

SEE-JEPA is a **readout experiment**, not a newly trained world model. Given
frames 1–14, a frozen V-JEPA 2.1 encoder/predictor produces its shortest
future unit, a tubelet covering frames 15–16. A trainable adapter maps that
**predicted** feature to the continuous-image latent of **frame 15**; a frozen
Cosmos-CI decoder then renders frame 15. The true frame and true-future JEPA
features never enter the causal prediction path. Only the adapter is trained.

This repository contains the independently executable single-frame
latent-readout experiments and their linear control. It includes the
[paper](docs/paper/SEE-JEPA_Paper.pdf),
[supplementary material](docs/paper/SEE-JEPA_Supplementary_Material.pdf), and
[21 seven-panel inference images](docs/inference_images/README.md), along with
[21 selected qualitative inference videos](docs/videos/README.md). These
selected exports are not the training or evaluation dataset. The repository
does **not** include the raw video corpus, upstream model code/weights,
latent caches, trained weights, or access tokens. Use only videos and models
for which you have permission, and report the dataset provenance and split
construction in any paper or model card. The table below transcribes the
paper's reported numbers rather than presenting a new evaluation performed
by this README update.

For a separate RGB-only post-processing pilot on the supplied inference
strips, see the [super-resolution experiment guide](docs/SR_EXPERIMENT.md).

**Submission anonymity:** this README links to named GitHub and Hugging Face
accounts. Do not use this repository URL as a blinded-submission artifact;
prepare a separately anonymized, rights-cleared snapshot if required by the
venue.

## Architecture and qualitative example

![SEE-JEPA architecture: causal prediction, training supervision, and evaluation-only diagnostics](docs/figures/architecture_diagram_exact.png)

**Figure 1.** The solid top path is the inference path. The middle path
computes a Cosmos target latent from true frame 15 **during training only**;
the bottom path compares predicted and true-future JEPA features **for
evaluation only**. The drawing shows the initial latent-MSE objective;
image-loss fine-tunes additionally backpropagate RGB MSE and LPIPS through
the frozen (but differentiable) Cosmos decoder.

![Six-panel future-frame qualitative comparison](docs/figures/inference_six_panels.png)

**Figure 2.** Same clip, frame 15: (a) observed context (frames 1–14),
(b) ground truth, (c) target-informed Cosmos reconstruction,
(d) predicted-JEPA readout after latent-MSE training,
(e) the same readout after RGB + AlexNet-LPIPS fine-tuning, and
(f) after RGB + VGG-LPIPS fine-tuning. Only (c) directly observes frame 15;
(d)–(f) decode a prediction made from context alone. These are illustrative
outputs, not a substitute for held-out metrics.

## Reported results

The supplied AAAI student-abstract draft reports the following **frame-15
test** results for the 75K experiment (60,000 train / 7,500 validation /
7,500 test clips). LPIPS here uses **AlexNet for evaluation**, including
the VGG-trained row. Lower is better except for PSNR. The last column is
MSE in the Cosmos latent space, not the weighted training objective.

| Readout | LPIPS ↓ | PSNR (dB) ↑ | RGB MSE ↓ | Latent MSE ↓ |
|---|---:|---:|---:|---:|
| Linear readout, latent MSE | 0.740 | 17.07 | 0.02346 | 4.114 |
| Predicted JEPA → adapter, latent MSE | 0.675 | **17.96** | **0.02036** | **3.805** |
| + RGB MSE + AlexNet-LPIPS | **0.405** | 17.88 | 0.02075 | 3.955 |
| + RGB MSE + VGG-LPIPS, MSE anchor | 0.476 | 17.92 | 0.02046 | 4.067 |
| Cosmos encode/decode of **true frame 15** (reference only) | 0.020 | 36.48 | 0.000295 | — |

The Cosmos row is **not a forecasting baseline**: it has the target image.
The linear row is the measured forecasting baseline on the same held-out
test set; the paper does not report a persistence row.
The AlexNet image-loss continuation lowers LPIPS by about 40% relative to
latent-MSE training, while PSNR and RGB MSE remain close; it also worsens
latent MSE slightly. This is an objective-dependent readout trade-off,
not evidence that the frozen predictor changed.

For an independent check, run `--test-only` with the exact held-out cache
and checkpoint. The generated `test_metrics.json` is the authoritative local
record; do not compare runs with different splits, preprocessing, or LPIPS
backbones as if they were paired.

## Repository map and experiment matrix

| Task | Files |
|---|---|
| Data manifests, local MP4/TAR reading, 16-frame decoding | `see_jepa/make_manifests.py`, `see_jepa/sources.py`, `see_jepa/video.py` |
| Frozen predictor, Cosmos tokenizer, model assets | `see_jepa/world_model.py`, `see_jepa/models.py`, `see_jepa/download_assets.py` |
| Predicted-feature/target-latent caching | `see_jepa/prepare_latents.py`, `see_jepa/data.py` |
| Residual and affine linear adapters | `see_jepa/adapter.py` |
| Latent-MSE and image-loss training/testing | `see_jepa/train_image_adapter.py` |
| Earlier L1 + cosine training and one-sample overfit | `see_jepa/train_adapter.py` |
| W&B, HF checkpoint publishing, single-clip inference | `see_jepa/tracking.py`, `see_jepa/infer.py` |
| Stage launcher | `scripts/run.sh` |

All six configurations train on **predicted** JEPA features. A cache made
from the same clips, checkpoint, crop, and decoder can be reused across
the 75K rows. “Effective batch” below is per-device batch × gradient
accumulation; these configs target one GPU.

| Experiment / config | Split | Objective | Epochs | Initial LR | Batch × accumulation | Validate every optimizer steps |
|---|---:|---|---:|---:|---:|---:|
| `l1_10k.yaml` | 9,500 / 500 / no test | latent L1 + 0.1 cosine | 20 | 2e-4 | 2 × 8 | 150 |
| `mse_10k.yaml` | 9,000 / 500 / 500 | latent MSE | 20 | 2e-4 | 2 × 8 | 300 |
| `mse_75k.yaml` | 60,000 / 7,500 / 7,500 | latent MSE | 5 | 2e-4 | 2 × 8 | 1,000 |
| `linear_75k.yaml` | same 75K split | affine 1×1 readout, latent MSE | 5 | 2e-4 | 2 × 8 | 3,750 |
| `image_finetune_75k.yaml` | same 75K split | 1 latent MSE + 5 RGB MSE + 2 AlexNet-LPIPS | 3 | 5e-5 | 2 × 8 | 1,000 |
| `vgg_anchor_75k.yaml` | same 75K split | 0.1 latent MSE + 10 RGB MSE + 1 VGG-LPIPS | 3 | 5e-5 | 2 × 8 | 1,000 |

The first four rows train from a fresh adapter. The last two **separately**
warm-start from the **same 75K latent-MSE best checkpoint**; do not chain
AlexNet and VGG fine-tunes if reproducing the table. The 75K stage uses
validation latent MSE to select `adapter_best.pt`; image fine-tunes select
by validation LPIPS. Validation is also performed at step 0 and at epoch
end when needed. `l1_10k.yaml` is a historical train/validation experiment,
not a held-out-test result for the paper.

## Setup on an NVIDIA host

```bash
git clone https://github.com/aayush-2021003/SEE-JEPA.git
cd SEE-JEPA
conda create -n see-jepa python=3.11 -y
conda activate see-jepa

# Install a CUDA-enabled torch/torchvision pair from the official PyTorch
# selector for this machine's driver; then install the remaining packages.
python -m pip install torch torchvision --index-url <CUDA_WHEEL_INDEX_FROM_PYTORCH>
python -m pip install -r requirements.txt
bash scripts/setup_official_models.sh
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python -m pip check
```

Replace the angle-bracketed CUDA index before running. In particular, do
not proceed if PyTorch is CPU-only. If the pinned upstream attention source
has a Q/K/V dtype mismatch on this setup, inspect the source revision and
run `python scripts/patch_vjepa_attention.py` (it fails if the expected
block changed). Record the upstream Git commit and all asset revisions.

Set credentials in the shell; never paste real values into tracked files:

```bash
export HF_TOKEN='YOUR_HUGGING_FACE_TOKEN'
export WANDB_API_KEY='YOUR_WANDB_API_KEY'
export WANDB_ENTITY='YOUR_WANDB_ENTITY'
export WANDB_PROJECT='SEE-JEPA'
```

Quotes around token values are fine and prevent shell interpretation.
For a private/offline test, pass `--no-wandb` on cache/train and
`--no-hf-push` on training. GPU memory needs depend on the upstream models
and whether RGB/LPIPS gradients are enabled; confirm with a short run
before leasing storage or a GPU for the full cache. The code does not
automatically select a device or capacity tier.

## Prepare assets, data, and cache

The repo does **not** download the video corpus. Provide authorized local
videos already divided into `train/`, `val/`, and `test/` directories under
`SEE_JEPA_DATA_ROOT`; each may contain MP4 files or paired MP4/JSON TAR
members. For ordinary MP4 directories:

```bash
export SEE_JEPA_DATA_ROOT='/absolute/path/to/video_splits'
export SEE_JEPA_CACHE_ROOT='/absolute/path/to/cache_frame15'
python -m see_jepa.make_manifests --data-root "$SEE_JEPA_DATA_ROOT"
bash scripts/run.sh assets configs/mse_75k.yaml
bash scripts/run.sh cache configs/mse_75k.yaml
bash scripts/run.sh validate configs/mse_75k.yaml --require-assets --require-cache
```

For TARs, provide `$SEE_JEPA_DATA_ROOT/{train,val,test}/{split}.json`
with `clip_keys` corresponding to the member or sidecar keys; no hosted
dataset downloader is bundled. `make_manifests` checks repeated relative
filenames but **does not prove source-video disjointness**. Establish the
source-level split yourself before caching, retain its manifest, and ensure
the expected counts in the selected YAML match. The 75K configuration
expects 60K/7.5K/7.5K; `mse_10k.yaml` expects 9K/500/500. For the older
`l1_10k.yaml`, use its distinct 9.5K/500 cache and `data.cache_root`.

Caching samples 16 frames, center-crops to 384×384, stores frozen predicted
JEPA features (`1408×1×24×24`) and frame-15 Cosmos-CI targets
(`16×48×48`) in small `.pt` shards. Validation/test caches also contain
true-future JEPA features and RGB diagnostics; they are **not** fed to
the predictor. Cache creation resumes from its manifest, provided its
metadata and model fingerprints match. Do not combine shards produced by
different crops, decoders, or upstream checkpoints. To reuse a cache from
another machine, copy the entire train/val/test cache tree, not just `.pt`
shards, then run `validate --require-cache`.

If the assets and exact cache already exist, skip `assets` and `cache` and
start with the validation command. To cache only one split during setup,
pass `--split train`, `--split val`, or `--split test` to the `cache` stage.

## Train and evaluate every included experiment

The launcher is `bash scripts/run.sh <stage> <config> [options]`. Start
with the 75K latent-MSE run, because both paper fine-tunes depend on it:

```bash
CONFIG=configs/mse_75k.yaml
bash scripts/run.sh validate "$CONFIG" --require-assets --require-cache
bash scripts/run.sh train "$CONFIG"
# Local: outputs/mse_75k/{adapter_best.pt,adapter_latest.pt,test_metrics.json}
```

Then run the **linear control** on the same cache and split (its scores
are currently unreported, not the draft's placeholder values):

```bash
bash scripts/run.sh train configs/linear_75k.yaml
# Local: outputs/linear_75k/test_metrics.json
```

Run each image-loss continuation from the original MSE best checkpoint.
The path may instead be a downloaded HF `best.pt` (instructions below).
The source checkpoint's geometry, split sizes, target frame, and model IDs
are checked before warm-start; only adapter weights are inherited, not
optimizer/scheduler state.

```bash
export SEE_JEPA_INIT_CHECKPOINT="$PWD/outputs/mse_75k/adapter_best.pt"
bash scripts/run.sh train configs/image_finetune_75k.yaml
bash scripts/run.sh train configs/vgg_anchor_75k.yaml
unset SEE_JEPA_INIT_CHECKPOINT
```

For separate 10K studies, provide the matching cache and run the desired
config. The L1 study has a dedicated trainer and no test split; the MSE
study has a held-out test split:

```bash
export SEE_JEPA_CACHE_ROOT='/absolute/path/to/matching_10k_cache'
bash scripts/run.sh validate configs/l1_10k.yaml --require-cache
bash scripts/run.sh train-l1 configs/l1_10k.yaml
# Optional diagnostic: one cached training clip, batch 1, LR 1e-3,
# scheduler off; use a separate outputs/l1_10k/overfit directory.
bash scripts/run.sh train-l1 configs/l1_10k.yaml --overfit

# Use a separate 9K/500/500 cache for this experiment:
export SEE_JEPA_CACHE_ROOT='/absolute/path/to/mse_10k_cache'
bash scripts/run.sh validate configs/mse_10k.yaml --require-cache
bash scripts/run.sh train configs/mse_10k.yaml
```

The L1 one-sample overfit mode is a *diagnostic*, not a generalization
claim. For the 75K/10K MSE/image trainer, a completed run automatically
loads its validation-selected best checkpoint and writes held-out test
metrics. To repeat **only** that test using a local best checkpoint:

```bash
export SEE_JEPA_CACHE_ROOT='/absolute/path/to/matching_75k_cache'
bash scripts/run.sh train configs/mse_75k.yaml --test-only --no-wandb --no-hf-push
```

`--test-only` still expects the config's train/val/test cache tree and
`outputs/<experiment>/adapter_best.pt`. Never test on validation clips or
choose a new checkpoint based on test performance. Keep a distinct output
directory for every fresh run: the trainer resumes from an existing
`adapter_latest.pt` when `training.resume: true`.

### W&B, checkpoints, and where outputs go

Training logs per-step losses/LR, validation at configured optimizer-step
intervals, at step 0, and at epoch boundaries when needed. When enabled,
it logs preview media (up to 20 examples for 75K), curves, a results
artifact, and final test metrics to W&B. A validation upload includes only
the preview subset, while metrics are computed over the **entire**
validation split. Cache progress is a separate W&B run. Inspect the
selected config's `tracking.run_name` and `experiment.output_dir` to avoid
confusing runs.

Local output directories hold `adapter_best.pt`, `adapter_latest.pt`,
`history.json`, `validation_history.json`, `loss_curves.png`, and
`test_metrics.json` (after final testing). Best means best on the configured
validation selection metric; latest means last completed epoch. By default,
HF upload is **off**. To publish **best, latest, and each epoch** to a
specific model repo, set the following *before* a training command:

```bash
export HF_REPO_ID='YOUR_ACCOUNT/YOUR_NEW_ADAPTER_REPO'
export SEE_JEPA_HF_PUSH=1
bash scripts/run.sh train configs/mse_75k.yaml
```

Use a **different** `HF_REPO_ID` for each experiment. The upload creates
`checkpoints/{best,latest,epoch_001,...}.pt` and corresponding
`metrics/*.json`; the code requests a private repo on creation. Check
visibility and metadata yourself before sharing. Local per-epoch files
are created when `huggingface.push_every_epoch` is enabled. An interrupted
run may not yet have an epoch checkpoint or final `test_metrics.json`.

## Published adapter checkpoints

The links below were checked against the public `Aaypom` model repositories
on 2026-09-29. They are **adapter** checkpoints; frozen V-JEPA/Cosmos
weights must be obtained separately. For each verified single-frame repo,
the `checkpoints/` directory contains all filenames available there.
Use `best.pt` for the paper's validation-selected readout, not `latest.pt`
by default. An epoch count denotes files observed, not a claim that a
stopped run completed its planned schedule.

| Run / use | HF best checkpoint | Other verified files |
|---|---|---|
| 75K latent MSE — source for both fine-tunes | [best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-adapter/blob/main/checkpoints/best.pt) | [latest + epochs 001–005](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-adapter/tree/main/checkpoints) |
| 75K RGB + AlexNet-LPIPS fine-tune | [best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-lpips-finetune-adapter/blob/main/checkpoints/best.pt) | [latest + epochs 001–003](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-lpips-finetune-adapter/tree/main/checkpoints) |
| 75K RGB + VGG-LPIPS with MSE anchor | [best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-jepawms-rgb-lpips-latent-mse-adapter/blob/main/checkpoints/best.pt) | [latest + epochs 001–003](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-jepawms-rgb-lpips-latent-mse-adapter/tree/main/checkpoints) |
| 75K higher-LR latent-MSE continuation, **stopped early** | [best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-high-lr-continue-adapter/blob/main/checkpoints/best.pt) | [latest + epochs 001–002](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-high-lr-continue-adapter/tree/main/checkpoints) |
| Earlier 10K L1/cosine readout | [best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-10k-adapter/blob/main/checkpoints/best.pt) | [latest.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-10k-adapter/blob/main/checkpoints/latest.pt) |
| Earlier 10K image-loss readout | [best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-10k-image-loss-adapter/blob/main/checkpoints/best.pt) | [latest.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-ci-predicted-1frame-10k-image-loss-adapter/blob/main/checkpoints/latest.pt) |

An archived four-frame adapter has verified
[best.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-predicted-4frames-adapter/blob/main/checkpoints/best.pt)
and [latest.pt](https://huggingface.co/Aaypom/vjepa21-cosmos-predicted-4frames-adapter/blob/main/checkpoints/latest.pt).
**Its architecture and
runner are not in this single-frame repo**, so do not load it with the
configs above. No public checkpoint was verified for the 75K linear
baseline or the standalone 10K latent-MSE config. Historical model
variants outside this repo are not claimed reproducible here.

To warm-start the 75K fine-tunes from the published MSE checkpoint:

```bash
export SEE_JEPA_INIT_CHECKPOINT="$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id="Aaypom/vjepa21-cosmos-ci-predicted-1frame-75k-drive-walk-mse-adapter", filename="checkpoints/best.pt"))')"
bash scripts/run.sh train configs/image_finetune_75k.yaml
```

For a held-out single-video visualization with a local **75K** checkpoint
and the matching upstream assets (at least 16 decodable frames):

```bash
bash scripts/run.sh infer configs/mse_75k.yaml \
  --input-video /absolute/path/to/held_out_clip.mp4 \
  --adapter-checkpoint "$PWD/outputs/mse_75k/adapter_best.pt" \
  --output-dir "$PWD/outputs/example_inference" --no-wandb
```

This creates the context video, ground-truth and predicted frame PNGs,
a comparison PNG, and `metrics.json`. Ground truth, Cosmos reconstruction,
and true-feature panels are diagnostic only; **only the predicted panel is
causal**. Single-video numbers are not a replacement for split-level test
metrics.

## Verification and limitations

```bash
python -m compileall -q see_jepa tests
python -m unittest discover -s tests -v
git status -sb
```

CPU tests check cache format, adapter geometry, gradients, and HF upload
naming. Full asset downloads, GPU caching, Cosmos decoder backpropagation,
and multi-epoch training require a CUDA machine. The official upstream
source/checkpoint revisions, source-video-disjoint split manifest,
preprocessing, test JSONs, and raw W&B runs should be archived before
claiming exact reproduction of the supplied paper. The earlier alternative
decoder-head experiment is separate and is **not** represented by these
configs or this results table.
