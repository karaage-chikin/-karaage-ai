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
- Image generation is the primary goal, but the image model and generation backend are not implemented yet.
- The model runs only while your computer and local server are running. A GitHub Pages site alone cannot run a neural network backend.

## Roadmap

1. Test the small text model and improve the data pipeline.
2. Improve tokenization, model architecture, evaluation, and dialogue training.
3. Add local conversation memory and retrieval over user-approved documents.
4. Develop an image-generation model from random initialization (primary milestone; not implemented yet).
5. Consider private remote hosting only after the hardware and ongoing costs are understood.

## Learning references

- [Hugging Face: Training a causal language model from scratch](https://huggingface.co/docs/course/chapter7/6)
- [PyTorch](https://pytorch.org/)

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
