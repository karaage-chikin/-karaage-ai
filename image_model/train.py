"""Training helpers for the tiny DDPM experiment."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .model import make_schedule

def train_model(model, dataset, steps=2000, batch_size=64, diffusion_steps=200, lr=2e-4, device=None, on_step=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    iterator = iter(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    betas, alphas, abar = make_schedule(diffusion_steps, device)
    for step in range(1, steps + 1):
        try:
            images, _ = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, _ = next(iterator)
        images = images.to(device) * 2 - 1
        t = torch.randint(0, diffusion_steps, (images.size(0),), device=device)
        noise = torch.randn_like(images)
        at = abar[t][:, None, None, None]
        noisy = torch.sqrt(at) * images + torch.sqrt(1 - at) * noise
        predicted = model(noisy, t)
        loss = F.mse_loss(predicted, noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if on_step and (step == 1 or step % 50 == 0):
            on_step(step, steps, float(loss.detach()))
    return model
