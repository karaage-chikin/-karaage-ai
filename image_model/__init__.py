"""Karaage AI image-generation research prototype: tiny DDPM trained from random initialization."""
from .model import TinyDenoiser, sample
from .train import train_model

__all__ = ["TinyDenoiser", "sample", "train_model"]
