"""CUDA Multi-Octave Perlin/Simplex Wrinkle & Surface Normal Shader.

Generates procedural heightmaps H(x, y) in VRAM (B x 1 x H x W float32 tensors)
and computes exact per-pixel surface normals N = normalize(-dH/dx, -dH/dy, 1).
Uses a custom CuPy CUDA RawKernel when running on CUDA with CuPy installed,
with a seamless pure-PyTorch tensor shader implementation alongside it.
"""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn.functional as F

try:
    import cupy as cp
    _HAS_CUPY = True
except Exception:
    cp = None
    _HAS_CUPY = False


_WRINKLE_CUDA_SRC = r"""
__device__ __forceinline__ float hash2(int ix, int iy, float s) {
    float n = sinf((float)ix * 127.1f + (float)iy * 311.7f + s * 74.7f) * 43758.5453123f;
    return n - floorf(n);
}

__device__ __forceinline__ float val_noise(float px, float py, float s) {
    int ix = (int)floorf(px);
    int iy = (int)floorf(py);
    float fx = px - (float)ix;
    float fy = py - (float)iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);

    float a = hash2(ix, iy, s);
    float b1 = hash2(ix + 1, iy, s);
    float c = hash2(ix, iy + 1, s);
    float d = hash2(ix + 1, iy + 1, s);

    float x1 = a + (b1 - a) * ux;
    float x2 = c + (d - c) * ux;
    return (x1 + (x2 - x1) * uy) * 2.0f - 1.0f;
}

extern "C" __global__
void procedural_foil_heightmap(
    float* __restrict__ out_h,
    const float* __restrict__ seeds,
    const float* __restrict__ crinkle_depths,
    const float* __restrict__ bend_strengths,
    int B, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * W;
    if (idx >= total) return;

    int hw = H * W;
    int b = idx / hw;
    int rem = idx % hw;
    int y = rem / W;
    int x = rem % W;

    float u = (float)x / (float)(W - 1);
    float v = (float)y / (float)(H - 1);
    float seed = seeds[b];
    float crinkle = crinkle_depths[b];
    float bend = bend_strengths[b];

    // Multi-octave ridged multifractal wrinkle heightmap (sharp aluminum creases)
    float ridged = 0.0f;
    float amp = 0.55f;
    float freq = 5.5f;
    float wx = val_noise(u * 3.5f, v * 3.5f, seed + 1.3f) * 0.28f;
    float wy = val_noise(u * 3.5f + 5.2f, v * 3.5f + 1.3f, seed + 2.9f) * 0.28f;

    for (int o = 0; o < 4; ++o) {
        float n = val_noise((u + wx) * freq, (v + wy) * freq, seed + (float)o * 11.7f);
        float r = 1.0f - fabsf(n);
        r = r * r;
        ridged += r * amp;
        freq *= 2.07f;
        amp *= 0.48f;
    }

    // Cylindrical curvature across the strip
    float du = u - 0.5f;
    float dv = v - 0.5f;
    float cyl = -bend * (du * du * 2.2f + dv * dv * 0.45f);

    // Metallic crimp knurling along right crimp seam (u in [0.76, 0.91]) and outer border
    float crimp_mask = 0.0f;
    if (u >= 0.765f && u <= 0.912f && v >= 0.11f && v <= 0.89f) {
        crimp_mask = 1.0f;
    } else if ((u >= 0.088f && u <= 0.912f && v >= 0.108f && v <= 0.892f) &&
               (u < 0.115f || v < 0.132f || v > 0.868f)) {
        crimp_mask = 0.75f;
    }
    float knurl = sinf(u * 260.0f + v * 130.0f) * sinf(u * 260.0f - v * 130.0f);
    float crimp_rib = sinf(u * 180.0f) * 0.5f + knurl * 0.5f;

    // Subtle horizontal brushed-foil micro-grain
    float grain = val_noise(u * 24.0f, v * 180.0f, seed + 41.0f) * 0.025f;

    float h = crinkle * (ridged * 1.10f + grain) + cyl + crimp_mask * crimp_rib * 0.09f;
    out_h[idx] = h;
}
"""

_COMPILED_WRINKLE_KERNEL = None


def _get_cupy_kernel():
    global _COMPILED_WRINKLE_KERNEL
    if not _HAS_CUPY:
        return None
    if _COMPILED_WRINKLE_KERNEL is None:
        try:
            _COMPILED_WRINKLE_KERNEL = cp.RawKernel(
                _WRINKLE_CUDA_SRC,
                "procedural_foil_heightmap",
                options=("--std=c++14",),
            )
        except Exception:
            _COMPILED_WRINKLE_KERNEL = False
    return _COMPILED_WRINKLE_KERNEL if _COMPILED_WRINKLE_KERNEL is not False else None


def _torch_value_noise(
    B: int,
    H: int,
    W: int,
    freq_y: int,
    freq_x: int,
    seeds: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized PyTorch 2D smooth gradient/value noise in [-1, 1], shape [B, 1, H, W]."""
    grid_h = max(freq_y, 2)
    grid_w = max(freq_x, 2)
    iy = torch.arange(grid_h, device=device, dtype=torch.float32).view(1, 1, grid_h, 1)
    ix = torch.arange(grid_w, device=device, dtype=torch.float32).view(1, 1, 1, grid_w)
    s = seeds.view(B, 1, 1, 1)
    raw = torch.sin(ix * 127.1 + iy * 311.7 + s * 74.7) * 43758.5453123
    lattice = (raw - torch.floor(raw)) * 2.0 - 1.0
    return F.interpolate(lattice, size=(H, W), mode="bicubic", align_corners=True)


def generate_heightmap_and_normals(
    B: int,
    H: int,
    W: int,
    seeds: torch.Tensor,
    crinkle_depths: torch.Tensor,
    bend_strengths: torch.Tensor,
    device: torch.device,
    normal_scale: float = 18.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate heightmap [B, 1, H, W] and exact surface normals [B, 3, H, W] on device.

    N = normalize(-dH/dx, -dH/dy, 1)
    """
    kernel = _get_cupy_kernel() if device.type == "cuda" else None
    heightmap: torch.Tensor

    if kernel is not None:
        try:
            cp_out = cp.empty((B, 1, H, W), dtype=cp.float32)
            cp_seeds = cp.from_dlpack(seeds.contiguous())
            cp_crinkle = cp.from_dlpack(crinkle_depths.contiguous())
            cp_bend = cp.from_dlpack(bend_strengths.contiguous())
            total = B * H * W
            threads = 256
            blocks = (total + threads - 1) // threads
            kernel(
                (blocks,),
                (threads,),
                (cp_out, cp_seeds, cp_crinkle, cp_bend, B, H, W),
            )
            heightmap = torch.from_dlpack(cp_out)
        except Exception:
            heightmap = _pytorch_heightmap(B, H, W, seeds, crinkle_depths, bend_strengths, device)
    else:
        heightmap = _pytorch_heightmap(B, H, W, seeds, crinkle_depths, bend_strengths, device)

    normals = compute_normals_from_heightmap(heightmap, scale=normal_scale)
    return heightmap, normals


def _pytorch_heightmap(
    B: int,
    H: int,
    W: int,
    seeds: torch.Tensor,
    crinkle_depths: torch.Tensor,
    bend_strengths: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Pure PyTorch vectorized multi-octave ridged wrinkle heightmap."""
    ridged = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    octaves = [(6, 9, 0.55, 1.0), (12, 18, 0.28, 11.7), (24, 36, 0.14, 23.4), (48, 72, 0.07, 35.1)]
    for fy, fx, amp, offset in octaves:
        n = _torch_value_noise(B, H, W, fy, fx, seeds + offset, device)
        r = (1.0 - torch.abs(n)) ** 2
        ridged = ridged + r * amp

    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)

    du = u - 0.5
    dv = v - 0.5
    cyl = -bend_strengths.view(B, 1, 1, 1) * (du * du * 2.2 + dv * dv * 0.45)

    in_strip = (u >= 0.088) & (u <= 0.912) & (v >= 0.108) & (v <= 0.892)
    in_crimp = (u >= 0.765) & (u <= 0.912) & (v >= 0.11) & (v <= 0.89)
    in_border = in_strip & ((u < 0.115) | (v < 0.132) | (v > 0.868))
    crimp_mask = torch.where(in_crimp, 1.0, torch.where(in_border, 0.75, 0.0))

    knurl = torch.sin(u * 320.0 + v * 160.0) * torch.sin(u * 320.0 - v * 160.0)
    crimp_rib = torch.sin(u * 210.0) * 0.5 + knurl * 0.5

    grain = _torch_value_noise(B, H, W, 160, 24, seeds + 41.0, device) * 0.025
    h = crinkle_depths.view(B, 1, 1, 1) * (ridged * 1.15 + grain) + cyl + crimp_mask * crimp_rib * 0.16
    return h


def compute_normals_from_heightmap(heightmap: torch.Tensor, scale: float = 18.0) -> torch.Tensor:
    """Compute exact surface normals N = normalize(-dH/dx, -dH/dy, 1) using Sobel gradients."""
    device = heightmap.device
    dtype = heightmap.dtype

    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3) / 8.0

    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3) / 8.0

    padded = F.pad(heightmap, (1, 1, 1, 1), mode="replicate")
    dh_dx = F.conv2d(padded, sobel_x) * scale
    dh_dy = F.conv2d(padded, sobel_y) * scale

    nz = torch.ones_like(dh_dx)
    normals = torch.cat([-dh_dx, -dh_dy, nz], dim=1)  # [B, 3, H, W]
    norm_len = torch.sqrt(torch.sum(normals * normals, dim=1, keepdim=True) + 1e-8)
    return normals / norm_len
