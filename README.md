# Karaage AI

A personal AI project focused on developing an original image-generation model. The chat interface is currently paused; image generation is the primary product direction.

**The first language model does not load pretrained weights or call a third-party text-generation API.** It implements a small decoder-only Transformer, a corpus-built character tokenizer, a training loop, checkpoint saving, and local inference using PyTorch for tensor operations and automatic differentiation.

## What “unlimited” means

Local inference has no per-request API quota or token bill. It is still limited by the computer's CPU/GPU speed, memory, electricity, and model size. Training from scratch requires suitable data and computation. This prototype is not yet comparable to a large commercial assistant.

## First milestone: train a tiny GPT from scratch

### Requirements

- Python 3.10+
- A computer with enough memory to run PyTorch
- Internet only to install Python packages; inference runs locally

### Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\\Scripts\\activate`.

### Training data

Put UTF-8 plain-text `.txt` files in `ai_core/data/`. The included `sample.txt` is only a tiny smoke-test corpus; it will not produce a useful assistant. Add a much larger, high-quality corpus (begin with tens of thousands of characters and grow from there). Use text you wrote yourself or have permission to use. Do not add private information.

### Train from random initialization

```bash
python -m ai_core.train --steps 300
```

The default model is deliberately small for a first test. Training may be slow on CPU. Increase `--steps`, `--width`, `--layers`, and `--block-size` only after confirming that the small model works. The checkpoint is saved locally to `ai_core/checkpoints/karaage-gpt.pt` and is excluded from Git.

### Try local text generation

```bash
python -m ai_core.chat
```

### Start the local API

Create a local `.env` file based on `.env.example` and set a long private key. Then run:

```bash
set -a && source .env && set +a
uvicorn ai_core.server:app --host 127.0.0.1 --port 8000
```

The API listens on localhost only. Check `http://127.0.0.1:8000/health`.

Open the frontend through a local static server (for example, `python -m http.server 5500` from the repository root), then set the frontend's API URL to `http://127.0.0.1:8000` and enter the same local key in Settings. The browser and Python server must be running on the same computer.

## Current limitations

- This is a character-level prototype, not a capable conversational AI yet.
- The starter corpus is too small for useful conversation; model quality depends heavily on the quality and quantity of training data.
- The browser UI and Python API need end-to-end testing on your computer.
- The original image model and inference API are implemented as an experimental 32×32 unconditional generator; a trained checkpoint and hosted API are still required for live generation.
- The model runs only while your computer and local server are running. A GitHub Pages site alone cannot run a neural network backend.

## Roadmap

1. Test the small text model and improve the data pipeline.
2. Improve tokenization, model architecture, evaluation, and dialogue training.
3. Add local conversation memory and retrieval over user-approved documents.
4. Train and improve the original image-generation model from random initialization; add text conditioning only after building a suitable licensed dataset.
5. Consider private remote hosting only after the hardware and ongoing costs are understood.

## Learning references

- [Hugging Face: Training a causal language model from scratch](https://huggingface.co/docs/course/chapter7/6)
- [PyTorch](https://pytorch.org/)

## Image-generation prototype (current focus)

The repository now includes a small DDPM denoiser implemented from random initialization in `image_model/`. It is an educational 32×32 image-generation experiment, not a text-to-image system and not comparable to modern image generators.

### Train from an iPad in Google Colab

[Open the Karaage AI image-training notebook](https://colab.research.google.com/github/karaage-chikin/-karaage-ai/blob/main/notebooks/Karaage_AI_Image_Training.ipynb).

The notebook automatically downloads CIFAR-10 through torchvision, trains a small U-Net denoiser from random weights, and saves a checkpoint and preview to Google Drive. The training path enables CUDA mixed precision, TF32, channels-last memory format, pinned-memory loading, and persistent data workers when a CUDA GPU is available. Image sampling uses a reduced-step DDIM path (default 50 steps rather than all 200 diffusion steps) to reduce generation latency; fewer steps can reduce image quality. No manual TXT or image upload is required.

The Colab notebook currently contains a self-contained reference implementation. The reusable Python implementation is in `image_model/`. The web UI remains a front-end shell; it does not yet run inference or accept text prompts. Free Colab GPU availability and runtime duration are not guaranteed.

## Image model engine and website connection

The image model is a small **unconditional** 32×32 DDPM experiment. It does not interpret text prompts. It is trained from random initialization on CIFAR-10; do not expect modern text-to-image quality.

### Train the compatible checkpoint in Colab

Open [Karaage AI image training](https://colab.research.google.com/github/karaage-chikin/-karaage-ai/blob/main/notebooks/Karaage_AI_Image_Training.ipynb), run all cells, and download `karaage-ddpm.pt`. The notebook and API use the same `image_model.TinyDenoiser` architecture and checkpoint format.

### Run the inference API

On a computer or hosted Python service, place the trained file at `image_model/checkpoints/karaage-ddpm.pt`, then set a private `KARAAGE_LOCAL_KEY` and run:

```bash
python -m pip install -r requirements.txt
uvicorn ai_core.server:app --host 0.0.0.0 --port 8000
```

For local use, set `KARAAGE_ALLOWED_ORIGIN=http://127.0.0.1:5500`. The API exposes `GET /health` and protected `POST /api/image`. Requests accept `count` (1–4) and DDIM `steps` (10–100). Do not expose the API without a strong private key and HTTPS.

### Hosted API

A Dockerfile and Render Blueprint (`render.yaml`) are included. Deploy the repository as a Render Blueprint, then set:
- `KARAAGE_LOCAL_KEY`: a long random secret (Render can generate it).
- `KARAAGE_ALLOWED_ORIGIN`: `https://karaage-chikin.github.io`.
- `KARAAGE_CHECKPOINT_URL`: a direct HTTPS download URL for your trained `karaage-ddpm.pt` file (for example, a public file release you control).

The hosted service downloads the checkpoint on startup. The free CPU service can sleep when idle and will be slower than a GPU; free hosting availability and limits can change. The GitHub Pages site itself cannot run PyTorch. After deployment, copy the service URL and generated secret into the site's **モデル開発 → 画像生成エンジン接続** settings.

## iPad-only browser workflow

You can edit the source in Safari and train the first model in Google Colab without installing Python on the iPad.

### Edit code in Safari

Open [github.dev for this repository](https://github.dev/karaage-chikin/-karaage-ai). This is the free browser editor. Edit files and use the Source Control view to commit changes. It does not run Python or provide a terminal.

### Train in Google Colab

[Open the Karaage AI training notebook in Colab](https://colab.research.google.com/github/karaage-chikin/-karaage-ai/blob/main/notebooks/Karaage_AI_Training.ipynb).

Run the notebook cells from top to bottom:
1. Load the GitHub source.
2. Install the Python dependencies in the temporary Colab runtime.
3. Upload your own UTF-8 `.txt` training files from the iPad Files picker.
4. Train the randomly initialized model.
5. Mount Google Drive and save the checkpoint.
6. Test text generation in the notebook.

The first run can use a repeated sample only to verify that the training code works. It is not meaningful training data. For useful learning, add a large, high-quality corpus you wrote or are licensed to use.

### Important limits

- Safari is supported by Colab, but free compute is not guaranteed and GPU quotas vary.
- Colab runtimes are temporary. Save checkpoints to Drive.
- The notebook is for interactive training and testing. Do not turn a free Colab runtime into a permanent public web server; Colab's policy and runtime limits do not support that use.
- A live public AI website needs a separately hosted inference computer. GitHub Pages alone cannot run the Python model.
