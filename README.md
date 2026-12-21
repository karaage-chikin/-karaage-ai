# Karaage AI

A personal AI project whose language model is implemented and trained from random initialization in this repository.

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
- Image generation is a separate and much larger model-development milestone. It is not implemented yet.
- The model runs only while your computer and local server are running. A GitHub Pages site alone cannot run a neural network backend.

## Roadmap

1. Test the small text model and improve the data pipeline.
2. Improve tokenization, model architecture, evaluation, and dialogue training.
3. Add local conversation memory and retrieval over user-approved documents.
4. Develop a separate image-generation model from random initialization.
5. Consider private remote hosting only after the hardware and ongoing costs are understood.

## Learning references

- [Hugging Face: Training a causal language model from scratch](https://huggingface.co/docs/course/chapter7/6)
- [PyTorch](https://pytorch.org/)
