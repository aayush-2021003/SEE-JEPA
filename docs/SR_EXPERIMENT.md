# Super-resolution pilot on SEE-JEPA visualizations

This is a **post-processing experiment**, not a new SEE-JEPA checkpoint or a
new evaluation of future prediction. It needs no V-JEPA or Cosmos assets.
The source in this repository is 21 WhatsApp-compressed, seven-panel JPEG
strips; each predicted panel is only about 220 pixels wide. These inputs
are suitable for a quick visual comparison, **not** for claiming an
improvement over the paper's 7,500-clip test metrics. If native
`predicted_frame_15.png` files are available, use those in a later run.

The pilot samples 20 of the 21 strips with seed 42, crops the ground-truth
and AlexNet-LPIPS predicted-readout panels, and applies:

1. Bicubic 2x (no learned restoration).
2. [RealESRGAN_x2plus](https://github.com/xinntao/Real-ESRGAN) (native 2x).
3. [SwinIR-M real-world x4 GAN](https://github.com/JingyunLiang/SwinIR) (shown at 2x).
4. [HYPIR-SD2](https://github.com/XPixelGroup/HYPIR) (generative x4; shown at 2x).

One six-view, two-row PNG is written per example: original, bicubic,
Real-ESRGAN, SwinIR, HYPIR, and ground truth. The original is enlarged with
nearest-neighbor interpolation *for display*; ground truth uses bicubic.
No face enhancement or text prompt is used. HYPIR has a fixed seed and an
empty caption. Treat its apparent extra detail as potentially invented.

## Vast.ai resources

Use **one NVIDIA GPU**. For these small crops, **16 GB VRAM is a practical
minimum** and **24 GB is the safer rental choice**, especially for HYPIR.
HYPIR's authors report a T4 can run their open model, but this is not a
guarantee for every software stack or input size. The three GPU stages run
sequentially, so their memory requirements do not add together. Allow
at least **40 GB of disk** (50 GB is safer) for the three repositories, environments,
model weights, and outputs. Run `nvidia-smi` before installing anything.
If an SR stage runs out of memory, reduce its tile or patch size; a 16 GB
instance may require this. Preparation and panel assembly run on CPU.

## 1. Clone and prepare inputs

Use a Vast image with a working NVIDIA driver and Conda. The commands below
create Python 3.10 environments. Substitute your instance's workspace path
if different. The CUDA 12.1 PyTorch wheels shown for the first two models
need a sufficiently recent NVIDIA driver; if `nvidia-smi` shows an older
driver, select a compatible wheel using the PyTorch selector.

```bash
cd /workspace
git clone https://github.com/aayush-2021003/SEE-JEPA.git
cd SEE-JEPA
nvidia-smi

python -m pip install Pillow
python scripts/sr_compare.py prepare \
  --input-dir docs/inference_images \
  --output-dir outputs/sr_pilot_20 \
  --count 20 --seed 42
```

`outputs/sr_pilot_20/manifest.json` records the selected source files,
SHA-256 hashes, crop geometry, and random seed. Inspect a few PNGs in
`outputs/sr_pilot_20/input/predicted_alex/` before spending GPU time.
For a one-sample smoke test, use a *new* output directory with `--count 1`.

## 2. Clone official SR implementations

Keep these repositories and their model weights **outside SEE-JEPA**. Record
their commits for the experiment log. The wrappers in `sr_compare.py` invoke
their official inference scripts rather than copying their source into this
research repository.

```bash
mkdir -p /workspace/sr_models
git clone https://github.com/xinntao/Real-ESRGAN.git /workspace/sr_models/Real-ESRGAN
git clone https://github.com/JingyunLiang/SwinIR.git /workspace/sr_models/SwinIR
git clone https://github.com/XPixelGroup/HYPIR.git /workspace/sr_models/HYPIR

git -C /workspace/sr_models/Real-ESRGAN rev-parse HEAD
git -C /workspace/sr_models/SwinIR rev-parse HEAD
git -C /workspace/sr_models/HYPIR rev-parse HEAD
```

Use separate Python environments because upstream dependencies differ.
The commands below use CUDA 12.1 PyTorch/torchvision wheels for Real-ESRGAN
and SwinIR. For another driver, choose a compatible pair using the
[PyTorch selector](https://pytorch.org/get-started/locally/). HYPIR's own
requirements pin PyTorch and torchvision. Do not install the full SEE-JEPA
training requirements for this RGB-only experiment.

### Real-ESRGAN

```bash
conda create -n sr-realesrgan python=3.10 -y
conda activate sr-realesrgan
python -m pip install 'numpy<2'
python -m pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'opencv-python<4.12'
cd /workspace/sr_models/Real-ESRGAN
python -m pip install -r requirements.txt
python -m pip install -e .
python -c 'import torch; assert torch.cuda.is_available()'

cd /workspace/SEE-JEPA
python scripts/sr_compare.py run-realesrgan \
  --output-dir outputs/sr_pilot_20 \
  --repo /workspace/sr_models/Real-ESRGAN --tile 256
conda deactivate
```

The official script downloads `RealESRGAN_x2plus.pth` if it is absent.
`--tile 128` may help if memory is tight.

### SwinIR

```bash
conda create -n sr-swinir python=3.10 -y
conda activate sr-swinir
python -m pip install 'numpy<2'
python -m pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'opencv-python-headless<4.12' requests 'timm==0.9.16' Pillow
python -c 'import torch; assert torch.cuda.is_available()'

cd /workspace/SEE-JEPA
python scripts/sr_compare.py run-swinir \
  --output-dir outputs/sr_pilot_20 \
  --repo /workspace/sr_models/SwinIR --tile 128
conda deactivate
```

The official script downloads its real-world x4 checkpoint if absent.
The wrapper copies its outputs into `outputs/sr_pilot_20/swinir_x4/`.

### HYPIR

HYPIR needs its published LoRA checkpoint **and** the Stable Diffusion 2.1
base model. The latter may require accepting the provider's terms and
authenticating with Hugging Face; do not put a token in a tracked file.
The open HYPIR release is marked non-commercial by its authors, so check
its terms before any broader use.

```bash
conda create -n sr-hypir python=3.10 -y
conda activate sr-hypir
cd /workspace/sr_models/HYPIR
python -m pip install -r requirements.txt
python -m pip install huggingface_hub Pillow
python -c 'import torch; assert torch.cuda.is_available()'

# Log in locally if the base model requires it: hf auth login
HYPIR_WEIGHT="$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id="lxq007/HYPIR", filename="HYPIR_sd2.pth"))')"

cd /workspace/SEE-JEPA
python scripts/sr_compare.py run-hypir \
  --output-dir outputs/sr_pilot_20 \
  --repo /workspace/sr_models/HYPIR \
  --weight-path "$HYPIR_WEIGHT" \
  --base-model stabilityai/stable-diffusion-2-1-base
conda deactivate
```

The wrapper uses the official HYPIR-SD2 parameters, empty captions,
4x native output, and seed 231. If the model download is inaccessible,
complete the first two SR stages and defer HYPIR rather than substituting
an untracked model.

## 3. Assemble comparison panels

```bash
cd /workspace/SEE-JEPA
python -m pip install Pillow
python scripts/sr_compare.py assemble --output-dir outputs/sr_pilot_20
```

View `outputs/sr_pilot_20/panels/example_sXX_sr_comparison.png`. Keep the
original strips and `manifest.json` alongside the panels. Compare object
identity and placement, not just sharpness. Upscaling a compressed montage
can improve appearance while inventing details; these panels should not be
mixed with native-resolution SEE-JEPA PSNR/LPIPS results.
