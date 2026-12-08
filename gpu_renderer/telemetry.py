"""GPU Telemetry Monitor using NVML (nvidia-ml-py) and PyTorch CUDA."""

from __future__ import annotations

import time
from typing import Dict, Any
import torch

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_AVAILABLE = True
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    _NVML_AVAILABLE = False
    _NVML_HANDLE = None


class TelemetryTracker:
    def __init__(self) -> None:
        self.last_throughput_ips: float = 0.0
        self.total_images_synthesized: int = 0
        self.last_batch_time_ms: float = 0.0
        self.last_batch_size: int = 0
        self.updated_at: float = time.time()

    def record_batch(self, batch_size: int, elapsed_sec: float) -> float:
        ips = batch_size / max(elapsed_sec, 1e-6)
        self.last_throughput_ips = round(ips, 2)
        self.total_images_synthesized += batch_size
        self.last_batch_time_ms = round(elapsed_sec * 1000.0, 2)
        self.last_batch_size = batch_size
        self.updated_at = time.time()
        return self.last_throughput_ips

    def snapshot(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU Fallback"

        vram_used_mb = 0.0
        vram_total_mb = 0.0
        gpu_util_pct = 0.0
        temp_c = 0
        power_w = 0.0

        if _NVML_AVAILABLE and _NVML_HANDLE is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
                util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
                vram_used_mb = round(mem.used / (1024 * 1024), 1)
                vram_total_mb = round(mem.total / (1024 * 1024), 1)
                gpu_util_pct = float(util.gpu)
                temp_c = int(pynvml.nvmlDeviceGetTemperature(_NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU))
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(_NVML_HANDLE) / 1000.0, 1)
                device_name = pynvml.nvmlDeviceGetName(_NVML_HANDLE)
                if isinstance(device_name, bytes):
                    device_name = device_name.decode("utf-8")
            except Exception:
                pass
        elif cuda_ok:
            vram_used_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
            vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)

        torch_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1) if cuda_ok else 0.0
        torch_reserved_mb = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1) if cuda_ok else 0.0
        vram_pct = round((vram_used_mb / vram_total_mb) * 100.0, 1) if vram_total_mb > 0 else 0.0

        return {
            "cuda_available": cuda_ok,
            "device_name": device_name,
            "vram_used_mb": vram_used_mb,
            "vram_total_mb": vram_total_mb,
            "vram_percent": vram_pct,
            "torch_allocated_mb": torch_alloc_mb,
            "torch_reserved_mb": torch_reserved_mb,
            "gpu_utilization_pct": gpu_util_pct,
            "temperature_c": temp_c,
            "power_watts": power_w,
            "throughput_ips": self.last_throughput_ips,
            "total_images_synthesized": self.total_images_synthesized,
            "last_batch_time_ms": self.last_batch_time_ms,
            "last_batch_size": self.last_batch_size,
            "timestamp": time.time(),
        }


GLOBAL_TELEMETRY = TelemetryTracker()
