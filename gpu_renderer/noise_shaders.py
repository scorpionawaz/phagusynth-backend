"""CUDA Faceted Voronoi Foil Crumple, Hinge Crease & Micro-Dot Embossing Shader.

Generates physically realistic crushed/crumpled stamped aluminum foil heightmaps
H(x, y) in VRAM (B x 1 x H x W float32 tensors):
  1. Two-scale Voronoi polyhedral foil facets (tightly packed flat/tilted metal polygons)
  2. 10 intersecting sharp planar hinge folds and tight crush crease ridges
  3. Whole-sheet staggered diamond/hexagonal embossed micro-dot texture
  4. Subtle cylindrical pocket curvature and heat-seal border knurling
  5. Exact per-pixel surface normals N = normalize(-dH/dx, -dH/dy, 1)

Uses a custom CuPy CUDA RawKernel when running on CUDA with CuPy installed,
with a matching pure-PyTorch tensor shader implementation alongside it.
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

// Compute anisotropic faceted Voronoi foil planes without uniform cobblestone moats
__device__ __forceinline__ float voronoi_crumple(
    float u, float v, float fx_freq, float fy_freq, float seed, float ridge_amp
) {
    float px = u * fx_freq;
    float py = v * fy_freq;
    int ix = (int)floorf(px);
    int iy = (int)floorf(py);

    float d1 = 1e9f;
    float d2 = 1e9f;
    float best_x = px;
    float best_y = py;
    float best_gx = 0.0f;
    float best_gy = 0.0f;
    float best_z = 0.0f;
    float active_edge = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = ix + dx;
            int ny = iy + dy;
            float jx = (float)nx + 0.08f + 0.84f * hash2(nx, ny, seed);
            float jy = (float)ny + 0.08f + 0.84f * hash2(nx + 37, ny + 91, seed);
            float dist2 = (px - jx) * (px - jx) + (py - jy) * (py - jy);
            if (dist2 < d1) {
                d2 = d1;
                d1 = dist2;
                best_x = jx;
                best_y = jy;
                best_gx = hash2(nx * 13 + 5, ny * 29 + 3, seed + 2.1f) * 2.0f - 1.0f;
                best_gy = hash2(nx * 19 + 11, ny * 41 + 7, seed + 4.7f) * 2.0f - 1.0f;
                best_z = hash2(nx * 23 + 17, ny * 31 + 13, seed + 8.3f) * 2.0f - 1.0f;
                active_edge = hash2(nx * 43 + 3, ny * 17 + 19, seed + 11.9f);
            } else if (dist2 < d2) {
                d2 = dist2;
            }
        }
    }

    float edge = sqrtf(d2 + 1e-6f) - sqrtf(d1 + 1e-6f);
    // Asymmetric crease highlight only on stronger facet junctions (prevents uniform cobblestone outline)
    float ridge_mask = fmaxf(0.0f, active_edge - 0.35f) * 1.5f;
    float ridge = expf(-edge * 18.0f) * ridge_amp * ridge_mask * ((best_z > 0.0f) ? 1.0f : -1.0f);
    // Planar tilted metallic facet interior
    float facet_plane = ((px - best_x) * best_gx + (py - best_y) * best_gy) * 0.22f + best_z * 0.06f;
    return facet_plane + ridge;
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

    float strip_mask = 0.0f;
    if (u >= 0.065f && u <= 0.935f && v >= 0.085f && v <= 0.915f) {
        strip_mask = 1.0f;
    }

    // 1. Two rotated anisotropic Voronoi crush facet layers (breaks regular tile alignment)
    float u_rot1 = u * 0.82f + v * 0.57f;
    float v_rot1 = -u * 0.57f + v * 0.82f;
    float u_rot2 = u * 0.64f - v * 0.77f;
    float v_rot2 = u * 0.77f + v * 0.64f;
    float facets1 = voronoi_crumple(u_rot1, v_rot1, 8.5f, 5.2f, seed + 3.7f, 0.12f);
    float facets2 = voronoi_crumple(u_rot2, v_rot2, 16.0f, 9.5f, seed + 19.3f, 0.08f);
    float facets = facets1 * 0.22f + facets2 * 0.14f;

    // 2. 18 densely packed sharp planar hinge folds & intersecting crush lines
    float folds = 0.0f;
    for (int k = 0; k < 18; ++k) {
        float r0 = hash2(k * 17 + 3, 19, seed);
        float r1 = hash2(k * 31 + 7, 43, seed);
        float r2 = hash2(k * 53 + 11, 71, seed);
        float r3 = hash2(k * 67 + 23, 97, seed);
        float ang = r0 * 3.14159265f;
        float ca = cosf(ang);
        float sa = sinf(ang);
        float u0 = 0.12f + 0.76f * r1;
        float v0 = 0.12f + 0.76f * r2;
        float slight_curve = val_noise(u * 2.8f, v * 2.8f, seed + (float)k * 9.7f) * 0.012f;
        float dist = (u - u0) * ca + (v - v0) * sa + slight_curve;
        float sign_k = (k & 1) ? 1.0f : -1.0f;
        float amp_k = (k < 6) ? 0.78f : (k < 12 ? 0.52f : 0.34f);

        // Localized fold length envelope so short internal crush folds start/stop naturally inside sheet
        float along = -(u - u0) * sa + (v - v0) * ca;
        float span = 0.20f + 0.65f * r3;
        float span_env = (k < 5) ? 1.0f : expf(-(along * along) / (span * span));

        float facet = tanhf(dist * 26.0f) * dist * 0.16f * sign_k * amp_k * span_env;
        float ridge = expf(-fabsf(dist) * 78.0f) * 0.044f * sign_k * amp_k * span_env;
        folds += facet + ridge;
    }

    // 3. Smooth broad bend + cylindrical strip curvature
    float du = u - 0.5f;
    float dv = v - 0.5f;
    float broad_bend = val_noise(u * 2.2f, v * 1.8f, seed + 1.3f) * 0.055f;
    float cyl = -bend * (du * du * 1.65f + dv * dv * 0.35f);

    // 4. Whole-sheet staggered diamond/hexagonal embossed micro-dot aluminum texture
    float gx_freq = 140.0f;
    float gy_freq = 92.0f;
    float cy_f = v * gy_freq;
    int row_idx = (int)floorf(cy_f);
    float stagger = (row_idx & 1) ? 0.5f : 0.0f;
    float fx = (u * gx_freq + stagger) - floorf(u * gx_freq + stagger) - 0.5f;
    float fy = cy_f - (float)row_idx - 0.5f;
    float dot_r2 = (fx * fx + fy * fy) * 4.0f;
    float dot_bump = fmaxf(0.0f, 1.0f - dot_r2 * 1.48f);
    dot_bump = dot_bump * dot_bump;

    // 5. Edge crimp border knurling
    float crimp_mask = 0.0f;
    if (u >= 0.765f && u <= 0.912f && v >= 0.11f && v <= 0.89f) {
        crimp_mask = 1.0f;
    } else if (strip_mask > 0.5f && (u < 0.115f || v < 0.132f || v > 0.868f)) {
        crimp_mask = 0.70f;
    }
    float crimp_dots = dot_bump * 0.75f + 0.25f * sinf(u * 220.0f);

    // Constrain folds/dots cleanly inside foil sheet bounds so table background stays crisp and clean
    float h = strip_mask * (
        crinkle * (facets * 1.35f + folds * 1.15f + broad_bend)
        + cyl
        + dot_bump * 0.0125f
        + crimp_mask * crimp_dots * 0.024f
    );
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


def _hash_vec(a: int | torch.Tensor, b_const: int | torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
    raw = torch.sin(a * 127.1 + b_const * 311.7 + seeds * 74.7) * 43758.5453123
    return raw - torch.floor(raw)


def _torch_voronoi_crumple(
    u: torch.Tensor,
    v: torch.Tensor,
    B: int,
    H: int,
    W: int,
    fx_freq: float,
    fy_freq: float,
    seeds: torch.Tensor,
    ridge_amp: float,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized 3x3 anisotropic Voronoi faceted foil planes without cobblestone moats."""
    px = u * fx_freq
    py = v * fy_freq
    ix = torch.floor(px)
    iy = torch.floor(py)
    s = seeds.view(B, 1, 1, 1)

    d1 = torch.full((B, 1, H, W), 1e9, device=device, dtype=torch.float32)
    d2 = torch.full((B, 1, H, W), 1e9, device=device, dtype=torch.float32)
    best_x = px.expand(B, 1, H, W).clone()
    best_y = py.expand(B, 1, H, W).clone()
    best_gx = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    best_gy = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    best_z = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    active_edge = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx = ix + float(dx)
            ny = iy + float(dy)
            jx = nx + 0.08 + 0.84 * _hash_vec(nx, ny, s)
            jy = ny + 0.08 + 0.84 * _hash_vec(nx + 37.0, ny + 91.0, s)
            dist2 = (px - jx) ** 2 + (py - jy) ** 2

            is_closer = dist2 < d1
            is_second = (~is_closer) & (dist2 < d2)

            d2 = torch.where(is_closer, d1, torch.where(is_second, dist2, d2))
            d1 = torch.where(is_closer, dist2, d1)

            gx_n = _hash_vec(nx * 13.0 + 5.0, ny * 29.0 + 3.0, s + 2.1) * 2.0 - 1.0
            gy_n = _hash_vec(nx * 19.0 + 11.0, ny * 41.0 + 7.0, s + 4.7) * 2.0 - 1.0
            gz_n = _hash_vec(nx * 23.0 + 17.0, ny * 31.0 + 13.0, s + 8.3) * 2.0 - 1.0
            act_n = _hash_vec(nx * 43.0 + 3.0, ny * 17.0 + 19.0, s + 11.9)

            best_x = torch.where(is_closer, jx, best_x)
            best_y = torch.where(is_closer, jy, best_y)
            best_gx = torch.where(is_closer, gx_n, best_gx)
            best_gy = torch.where(is_closer, gy_n, best_gy)
            best_z = torch.where(is_closer, gz_n, best_z)
            active_edge = torch.where(is_closer, act_n, active_edge)

    edge = torch.sqrt(d2 + 1e-6) - torch.sqrt(d1 + 1e-6)
    ridge_mask = torch.clamp(active_edge - 0.35, min=0.0) * 1.5
    ridge_sign = torch.where(best_z > 0.0, 1.0, -1.0)
    ridge = torch.exp(-edge * 18.0) * ridge_amp * ridge_mask * ridge_sign
    facet_plane = ((px - best_x) * best_gx + (py - best_y) * best_gy) * 0.22 + best_z * 0.06
    return facet_plane + ridge


def generate_heightmap_and_normals(
    B: int,
    H: int,
    W: int,
    seeds: torch.Tensor,
    crinkle_depths: torch.Tensor,
    bend_strengths: torch.Tensor,
    device: torch.device,
    normal_scale: float = 24.0,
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
    """Pure PyTorch vectorized rotated Voronoi crush facets + 18 tight planar folds + micro-dots."""
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)

    u_rot1 = u * 0.82 + v * 0.57
    v_rot1 = -u * 0.57 + v * 0.82
    u_rot2 = u * 0.64 - v * 0.77
    v_rot2 = u * 0.77 + v * 0.64
    facets1 = _torch_voronoi_crumple(u_rot1, v_rot1, B, H, W, 8.5, 5.2, seeds + 3.7, 0.12, device)
    facets2 = _torch_voronoi_crumple(u_rot2, v_rot2, B, H, W, 16.0, 9.5, seeds + 19.3, 0.08, device)
    facets = facets1 * 0.22 + facets2 * 0.14

    folds = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    for k in range(18):
        r0 = _hash_vec(float(k * 17 + 3), 19.0, seeds).view(B, 1, 1, 1)
        r1 = _hash_vec(float(k * 31 + 7), 43.0, seeds).view(B, 1, 1, 1)
        r2 = _hash_vec(float(k * 53 + 11), 71.0, seeds).view(B, 1, 1, 1)
        r3 = _hash_vec(float(k * 67 + 23), 97.0, seeds).view(B, 1, 1, 1)
        ang = r0 * math.pi
        ca = torch.cos(ang)
        sa = torch.sin(ang)
        u0 = 0.12 + 0.76 * r1
        v0 = 0.12 + 0.76 * r2
        slight_curve = _torch_value_noise(B, H, W, 3, 3, seeds + k * 9.7, device) * 0.012
        dist = (u - u0) * ca + (v - v0) * sa + slight_curve
        sign_k = 1.0 if (k % 2 == 1) else -1.0
        amp_k = 0.78 if k < 6 else (0.52 if k < 12 else 0.34)
        along = -(u - u0) * sa + (v - v0) * ca
        span = 0.20 + 0.65 * r3
        span_env = 1.0 if k < 5 else torch.exp(-(along * along) / (span * span))
        facet = torch.tanh(dist * 26.0) * dist * 0.16 * sign_k * amp_k * span_env
        ridge = torch.exp(-torch.abs(dist) * 78.0) * 0.044 * sign_k * amp_k * span_env
        folds = folds + facet + ridge

    broad_bend = _torch_value_noise(B, H, W, 2, 3, seeds + 1.3, device) * 0.055
    du = u - 0.5
    dv = v - 0.5
    cyl = -bend_strengths.view(B, 1, 1, 1) * (du * du * 1.65 + dv * dv * 0.35)

    in_strip = (u >= 0.065) & (u <= 0.935) & (v >= 0.085) & (v <= 0.915)
    gx_freq = 140.0
    gy_freq = 92.0
    cy_f = v * gy_freq
    row_idx = torch.floor(cy_f)
    stagger = torch.where((row_idx.to(torch.int32) & 1) == 1, 0.5, 0.0)
    fx = (u * gx_freq + stagger) - torch.floor(u * gx_freq + stagger) - 0.5
    fy = cy_f - row_idx - 0.5
    dot_r2 = (fx * fx + fy * fy) * 4.0
    dot_bump = torch.clamp(1.0 - dot_r2 * 1.48, min=0.0) ** 2

    in_crimp = (u >= 0.765) & (u <= 0.912) & (v >= 0.11) & (v <= 0.89)
    in_border = in_strip & ((u < 0.115) | (v < 0.132) | (v > 0.868))
    crimp_mask = torch.where(in_crimp, 1.0, torch.where(in_border, 0.70, 0.0))
    crimp_dots = dot_bump * 0.75 + 0.25 * torch.sin(u * 220.0)

    h = in_strip.float() * (
        crinkle_depths.view(B, 1, 1, 1) * (facets * 1.35 + folds * 1.15 + broad_bend)
        + cyl
        + dot_bump * 0.0125
        + crimp_mask * crimp_dots * 0.024
    )
    return h


def compute_normals_from_heightmap(heightmap: torch.Tensor, scale: float = 24.0) -> torch.Tensor:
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
