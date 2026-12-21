"""Small DDPM denoiser and accelerated DDIM sampler (trained from random initialization)."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    scale = math.log(10000) / max(half - 1, 1)
    freq = torch.exp(torch.arange(half, device=t.device) * -scale)
    phase = t.float()[:, None] * freq[None, :]
    emb = torch.cat([phase.sin(), phase.cos()], dim=1)
    return F.pad(emb, (0, dim - emb.shape[1])) if emb.shape[1] < dim else emb


class ResBlock(nn.Module):
    def __init__(self, channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.time = nn.Linear(time_dim, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h * 0.5


class TinyDenoiser(nn.Module):
    def __init__(self, channels=64, time_dim=128):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.in_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.Conv2d(channels, channels * 2, 4, stride=2, padding=1)
        self.block1 = ResBlock(channels * 2, time_dim)
        self.mid = ResBlock(channels * 2, time_dim)
        self.up = nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1)
        self.block2 = ResBlock(channels, time_dim)
        self.out_norm = nn.GroupNorm(8, channels)
        self.out = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.time_dim))
        h = self.in_conv(x)
        h = self.down(h)
        h = self.block1(h, temb)
        h = self.mid(h, temb)
        h = self.up(h)
        h = self.block2(h, temb)
        return self.out(F.silu(self.out_norm(h)))


def make_schedule(steps, device):
    betas = torch.linspace(1e-4, 0.02, steps, device=device)
    alphas = 1.0 - betas
    return betas, alphas, torch.cumprod(alphas, dim=0)


@torch.inference_mode()
def sample(model, count=1, steps=40, diffusion_steps=200, device=None):
    """Generate unconditional 32x32 samples with accelerated deterministic DDIM."""
    device = device or next(model.parameters()).device
    model.eval()
    _, _, abar = make_schedule(diffusion_steps, device)
    times = torch.linspace(diffusion_steps - 1, 0, min(steps, diffusion_steps), device=device).long()
    times = torch.unique_consecutive(times)
    x = torch.randn(count, 3, 32, 32, device=device)
    use_cuda = torch.device(device).type == "cuda"
    if use_cuda:
        x = x.contiguous(memory_format=torch.channels_last)
        model.to(memory_format=torch.channels_last)
    for index, time_index in enumerate(times):
        t = torch.full((count,), int(time_index), device=device, dtype=torch.long)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
            eps = model(x, t).float()
        a_t = abar[time_index]
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        if index == len(times) - 1:
            x = x0
        else:
            a_prev = abar[times[index + 1]]
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return ((x.clamp(-1, 1) + 1) / 2).cpu()
