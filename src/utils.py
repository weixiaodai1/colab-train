import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_pref: str = "auto") -> torch.device:
    """Select computation device based on preference and availability."""
    if device_pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_pref)


def save_checkpoint(state: dict, save_dir: str, filename: str = "best.pt") -> str:
    """Save model/optimizer checkpoint to disk."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save(state, path)
    return path


def load_checkpoint(path: str, device: torch.device) -> dict:
    """Load checkpoint from disk onto target device."""
    return torch.load(path, map_location=device, weights_only=False)
