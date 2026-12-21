"""Fast, resumable training for Karaage AI's from-scratch CIFAR-10 DDPM."""
from pathlib import Path
import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .model import TinyDenoiser, make_schedule


def train_model(model, dataset, steps=2000, batch_size=128, diffusion_steps=200,
                lr=2e-4, device=None, on_step=None, checkpoint=None, save_every=500,
                optimizer_state=None, start_step=0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        model = model.to(memory_format=torch.channels_last)
    model.to(device).train()
    workers = min(4, os.cpu_count() or 2)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=use_cuda, persistent_workers=workers > 0, drop_last=True)
    iterator = iter(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)
    _, _, abar = make_schedule(diffusion_steps, device)
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
    for step in range(start_step + 1, start_step + steps + 1):
        try:
            images, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, _ = next(iterator)
        images = images.to(device, non_blocking=use_cuda).mul_(2).sub_(1)
        if use_cuda:
            images = images.contiguous(memory_format=torch.channels_last)
        t = torch.randint(0, diffusion_steps, (images.size(0),), device=device)
        noise = torch.randn_like(images)
        at = abar[t][:, None, None, None]
        noisy = at.sqrt() * images + (1 - at).sqrt() * noise
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_cuda, dtype=torch.float16):
            predicted = model(noisy, t)
            loss = F.mse_loss(predicted.float(), noise.float())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        value = float(loss.detach())
        if on_step and (step == start_step + 1 or step % 25 == 0):
            on_step(step, start_step + steps, value)
        if checkpoint and save_every and step % save_every == 0:
            save_checkpoint(model, optimizer, checkpoint, step, diffusion_steps)
    if checkpoint:
        save_checkpoint(model, optimizer, checkpoint, start_step + steps, diffusion_steps)
    return model


def save_checkpoint(model, optimizer, path, step, diffusion_steps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "step": step, "diffusion_steps": diffusion_steps,
                "architecture": "TinyDenoiser-64"}, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000, help="additional training steps")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--checkpoint", default="image_model/checkpoints/karaage-ddpm.pt")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = args.batch_size or (128 if device == "cuda" else 16)
    transform = transforms.ToTensor()
    data = datasets.CIFAR10("data", train=True, download=True, transform=transform)
    model = TinyDenoiser().to(device)
    optimizer_state = None
    start_step = 0
    if args.resume and Path(args.checkpoint).exists():
        saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if saved.get("architecture") != "TinyDenoiser-64":
            raise ValueError("Checkpoint architecture does not match TinyDenoiser-64")
        model.load_state_dict(saved["model"])
        optimizer_state = saved.get("optimizer")
        start_step = int(saved.get("step", 0))
        print("Resuming from step", start_step)
    def progress(step, total, loss):
        print(f"step {step}/{total} loss={loss:.5f}", flush=True)
    train_model(model, data, steps=args.steps, batch_size=batch, device=device,
                on_step=progress, checkpoint=args.checkpoint,
                optimizer_state=optimizer_state, start_step=start_step)
    print("Saved:", args.checkpoint)


if __name__ == "__main__":
    main()
