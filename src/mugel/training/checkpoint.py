"""Checkpoint loading shared by training and frozen evaluation."""
from pathlib import Path

import torch


def load_checkpoint(path, device='cpu'):
    return torch.load(Path(path), map_location=device, weights_only=True)


def save_atomic(state, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)
