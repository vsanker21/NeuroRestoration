"""Lightweight GPU detection for training backends (scVI, etc.)."""
from __future__ import annotations


def torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def scvi_train_kwargs(prefer_gpu: bool = True) -> dict:
    """
    Lightning / scVI training kwargs.

    Uses GPU when available and prefer_gpu=True; otherwise CPU.
  """
    if prefer_gpu and torch_cuda_available():
        import torch

        return {
            "accelerator": "gpu",
            "devices": 1,
            "device_name": torch.cuda.get_device_name(0),
        }
    return {"accelerator": "cpu", "devices": 1, "device_name": "cpu"}
