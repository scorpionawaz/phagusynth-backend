"""Physically Based Metallic Specular Glare (Blinn-Phong + GGX) & GPU Camera Degradation Pass.

- Simulates harsh pharmacy fluorescent tubes / smartphone flash at randomized azimuth/elevation angles
- Computes specular reflection I_spec = k_s * (N . H)^alpha across foil ridges & PVC domes
- Batched GPU perspective homography warps, directional motion blur, chromatic aberration,
  and Poisson-Gaussian low-light sensor noise
"""

from __future__ import annotations

import math
from typing import List, Tuple
import torch
import torch.nn.functional as F

from backend.engine.recipe import SceneGraphRecipe


def apply_blinn_phong_glare(
    albedo: torch.Tensor,
    ink_mask: torch.Tensor,
    normals: torch.Tensor,
    dome_spec: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Blinn-Phong + GGX-style metallic specular glare in VRAM.

    Returns:
        lit_rgb: [B, 3, H, W] in [0, 1]
        glare_map: [B, 1, H, W] normalized glare intensity heatmap
    """
    B, _, H, W = albedo.shape

    az_rad = torch.tensor(
        [math.radians(r.light_azimuth_deg) for r in recipes], device=device, dtype=torch.float32
    )
    el_rad = torch.tensor(
        [math.radians(r.light_elevation_deg) for r in recipes], device=device, dtype=torch.float32
    )
    glare_k = torch.tensor(
        [r.physics.glare_intensity for r in recipes], device=device, dtype=torch.float32
    ).view(B, 1, 1, 1)

    # Light direction L [B, 3, 1, 1]
    lx = torch.cos(el_rad) * torch.cos(az_rad)
    ly = torch.cos(el_rad) * torch.sin(az_rad)
    lz = torch.sin(el_rad)
    L = torch.stack([lx, ly, lz], dim=1).view(B, 3, 1, 1)
    L = L / torch.sqrt(torch.sum(L * L, dim=1, keepdim=True) + 1e-8)

    # View vector V = (0, 0, 1), Halfway vector H = normalize(L + V)
    V = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    H_vec = L + V
    H_vec = H_vec / torch.sqrt(torch.sum(H_vec * H_vec, dim=1, keepdim=True) + 1e-8)

    # Spatial fluorescent tube highlight envelope across foil surface
    u = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    shift_x = 0.42 * lx.view(B, 1, 1, 1)
    shift_y = 0.42 * ly.view(B, 1, 1, 1)
    # Fluorescent strip tube direction perpendicular to light azimuth
    tube_proj = (u - shift_x) * torch.cos(az_rad).view(B, 1, 1, 1) + (v - shift_y) * torch.sin(az_rad).view(B, 1, 1, 1)
    tube_band = torch.exp(-(tube_proj ** 2) / (0.14 + 0.12 * glare_k))

    # Diffuse Lambertian term
    n_dot_l = torch.clamp(torch.sum(normals * L, dim=1, keepdim=True), min=0.0)
    diffuse = 0.48 + 0.62 * n_dot_l

    # Blinn-Phong specular: I_spec = k_s * (N . H)^alpha
    n_dot_h = torch.clamp(torch.sum(normals * H_vec, dim=1, keepdim=True), min=0.0)

    # Broad metallic foil sheen (alpha = 14) + sharp white-out fluorescent flash lobe (alpha = 64)
    broad_spec = torch.pow(n_dot_h, 14.0) * (0.28 + 0.45 * glare_k)
    sharp_spec = torch.pow(n_dot_h, 58.0) * (0.35 + 1.35 * glare_k) * (0.45 + 0.75 * tube_band)

    # Metallic reflectivity k_s: high on bare embossed aluminum & PVC domes, lower on matte printed ink
    k_s = (1.0 - 0.58 * ink_mask) + 0.55 * dome_spec
    i_spec = k_s * (broad_spec + sharp_spec)

    # Slight cool-white fluorescent tint on specular glare
    spec_color = torch.tensor([0.98, 0.99, 1.0], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    lit = albedo * diffuse + spec_color * i_spec

    glare_map = torch.clamp(i_spec, 0.0, 1.0)
    return torch.clamp(lit, 0.0, 1.0), glare_map


def build_perspective_homographies(
    recipes: List[SceneGraphRecipe],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute batched 3x3 perspective homography matrices H_fwd and H_inv in [-1, 1] space."""
    B = len(recipes)
    H_fwd = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)
    H_inv = torch.zeros((B, 3, 3), device=device, dtype=torch.float32)

    focal = 2.4
    for b, rec in enumerate(recipes):
        rx = math.radians(rec.camera_pitch_deg)
        ry = math.radians(rec.camera_yaw_deg)
        rz = math.radians(rec.camera_roll_deg)

        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)

        Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
        Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
        Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)

        R = Rz @ Ry @ Rx
        # Homography of plane z=0 projected through camera at (0, 0, focal)
        # p_cam = [r1, r2, t] * [x, y, 1]^T with t = [0, 0, focal]^T
        # Scale x, y by focal so identity rotation maps [-1, 1] -> [-1, 1]
        H_mat = torch.stack([
            R[:, 0] * focal,
            R[:, 1] * focal,
            torch.tensor([0.0, 0.0, focal], dtype=torch.float32),
        ], dim=1)
        # Normalize row scale by H_mat[2, 2]
        H_mat = H_mat / H_mat[2, 2]
        # Slight zoom out when tilt is large so strip corners stay inside frame
        scale = 1.0 - 0.14 * min(rec.physics.camera_tilt_deg / 45.0, 1.0)
        S = torch.diag(torch.tensor([scale, scale, 1.0], dtype=torch.float32))
        H_mat = S @ H_mat
        H_fwd[b] = H_mat.to(device)
        H_inv[b] = torch.linalg.inv(H_mat).to(device)

    return H_fwd, H_inv


def _synthesise_bench_background(B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
    """Create a dark forensic lab / pharmacy inspection bench background in VRAM."""
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    # Subtle radial vignette + fine brushed slate texture
    r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
    vignette = torch.clamp(1.0 - r2 * 0.9, 0.35, 1.0)
    grain = 0.015 * torch.sin(u * 290.0 + v * 40.0) * torch.cos(v * 240.0)
    base = torch.tensor([0.11, 0.13, 0.16], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    bg = base * vignette + grain
    return bg.expand(B, 3, H, W).clamp(0.0, 1.0)


def apply_camera_and_sensor_degradation(
    lit_rgb: torch.Tensor,
    glare_map: torch.Tensor,
    normals: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    H_inv: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply batched perspective homography, motion blur, chromatic aberration & Poisson-Gaussian noise."""
    B, _, H, W = lit_rgb.shape

    # Strip alpha mask in pre-homography space (strip is [0.088..0.912, 0.108..0.892])
    u0 = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v0 = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    strip_alpha = ((u0 >= 0.088) & (u0 <= 0.912) & (v0 >= 0.108) & (v0 <= 0.892)).float().expand(B, 1, H, W)

    # 1. Perspective Homography Warp via F.grid_sample
    gx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    ones = torch.ones_like(grid_x)
    cam_pts = torch.stack([grid_x, grid_y, ones], dim=-1).view(1, H * W, 3).expand(B, H * W, 3)

    src_homog = torch.bmm(cam_pts, H_inv.transpose(1, 2))  # [B, H*W, 3]
    z = torch.where(torch.abs(src_homog[..., 2:3]) < 1e-4, torch.full_like(src_homog[..., 2:3], 1e-4), src_homog[..., 2:3])
    src_uv = (src_homog[..., :2] / z).view(B, H, W, 2)

    warped_strip = F.grid_sample(lit_rgb, src_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
    warped_alpha = F.grid_sample(strip_alpha, src_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
    warped_glare = F.grid_sample(glare_map, src_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
    warped_normals = F.grid_sample(normals, src_uv, mode="bilinear", padding_mode="border", align_corners=True)

    # Soft drop shadow shifted slightly down-right on bench
    shadow_uv = src_uv - torch.tensor([0.022, 0.028], device=device, dtype=torch.float32).view(1, 1, 1, 2)
    shadow_alpha = F.grid_sample(strip_alpha, shadow_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
    shadow_alpha = F.avg_pool2d(shadow_alpha, kernel_size=9, stride=1, padding=4)

    bench = _synthesise_bench_background(B, H, W, device)
    bench_shadowed = bench * (1.0 - 0.58 * shadow_alpha * (1.0 - warped_alpha))
    img = bench_shadowed * (1.0 - warped_alpha) + warped_strip * warped_alpha

    # 2. Directional Motion Blur (batched grouped conv2d)
    blur_levels = torch.tensor([r.physics.motion_blur for r in recipes], device=device, dtype=torch.float32)
    if (blur_levels > 0.02).any():
        ksize = 7
        half = ksize // 2
        # Build per-sample directional line kernel
        kx = torch.arange(-half, half + 1, device=device, dtype=torch.float32).view(1, 1, ksize)
        ky = torch.arange(-half, half + 1, device=device, dtype=torch.float32).view(1, ksize, 1)
        angles = torch.tensor(
            [math.radians((r.seed % 180)) for r in recipes], device=device, dtype=torch.float32
        ).view(B, 1, 1)
        ca, sa = torch.cos(angles), torch.sin(angles)
        dist_perp = torch.abs(-sa * kx + ca * ky)
        dist_para = torch.abs(ca * kx + sa * ky)
        length = (1.0 + blur_levels * 3.0).view(B, 1, 1)
        kern = torch.exp(-(dist_perp ** 2) / 0.45) * (dist_para <= length).float()
        kern = kern / torch.clamp(kern.sum(dim=(1, 2), keepdim=True), min=1e-6)
        # Apply via grouped conv2d over B*3 channels
        kern_3 = kern.unsqueeze(1).expand(B, 3, ksize, ksize).reshape(B * 3, 1, ksize, ksize)
        blurred = F.conv2d(img.reshape(1, B * 3, H, W), kern_3, padding=half, groups=B * 3).reshape(B, 3, H, W)
        bw = torch.clamp(blur_levels, 0.0, 1.0).view(B, 1, 1, 1)
        img = img * (1.0 - bw) + blurred * bw

    # 3. Radial Chromatic Aberration (subtle RGB lateral shift)
    ca_levels = torch.tensor([r.physics.chromatic_aberration for r in recipes], device=device, dtype=torch.float32)
    if (ca_levels > 0.02).any():
        ca_scale = (ca_levels * 0.008).view(B, 1, 1, 1)
        base_g = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)
        r_grid = base_g * (1.0 - ca_scale)
        b_grid = base_g * (1.0 + ca_scale)
        r_ch = F.grid_sample(img[:, 0:1], r_grid, mode="bilinear", padding_mode="border", align_corners=True)
        b_ch = F.grid_sample(img[:, 2:3], b_grid, mode="bilinear", padding_mode="border", align_corners=True)
        img = torch.cat([r_ch, img[:, 1:2], b_ch], dim=1)

    # 4. Poisson-Gaussian Low-Light Sensor Noise
    noise_levels = torch.tensor([r.physics.sensor_noise for r in recipes], device=device, dtype=torch.float32)
    if (noise_levels > 0.005).any():
        sigma_read = (noise_levels * 0.055).view(B, 1, 1, 1)
        sigma_shot = (noise_levels * 0.040).view(B, 1, 1, 1) * torch.sqrt(torch.clamp(img, min=0.01))
        n_gauss = torch.randn_like(img)
        img = img + n_gauss * (sigma_read + sigma_shot)

    return torch.clamp(img, 0.0, 1.0), warped_glare, warped_normals
