"""Hardware inspection helpers."""
import platform
import torch

def hardware_info():
    return {"platform": platform.platform(), "cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
