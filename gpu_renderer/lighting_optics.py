"""Physically Based Metallic Specular Glare (Blinn-Phong + GGX) & GPU Camera Degradation Pass.

- Simulates harsh pharmacy fluorescent tubes / smartphone flash at randomized azimuth/elevation angles
- Computes specular reflection I_spec = k_s * (N . H)^alpha across foil ridges & PVC domes
- Batched GPU perspective homography warps, directional motion blur, chromatic aberration,
  and Poisson-Gaussian low-light sensor noise
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple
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
    heightmap: Optional[torch.Tensor] = None,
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

    if heightmap is not None:
        # 12-step GPU heightfield ray-marched cast shadows from 3D pill mountains & burst foil flaps
        h_smooth = F.avg_pool2d(heightmap, kernel_size=3, stride=1, padding=1)
        gx_ray = u.expand(B, 1, H, W).squeeze(1)
        gy_ray = v.expand(B, 1, H, W).squeeze(1)
        uv_base = torch.stack([gx_ray, gy_ray], dim=-1)  # [B, H, W, 2]

        horiz = torch.clamp(torch.sqrt(lx * lx + ly * ly + 1e-6), min=0.28)
        dir_x = (lx / horiz).view(B, 1, 1, 1)
        dir_y = (ly / horiz).view(B, 1, 1, 1)
        step_uv = torch.cat([dir_x * 0.0085, dir_y * 0.0085], dim=-1)  # [B, 1, 1, 2]
        step_z = (torch.clamp(lz, min=0.25) / horiz * 0.072).view(B, 1, 1, 1)

        cast_shadow = torch.zeros_like(heightmap)
        for k_dist in (1.0, 2.0, 3.2, 4.6, 6.2, 8.0, 10.2, 12.8):
            sample_loc = uv_base + step_uv * k_dist
            h_occ = F.grid_sample(h_smooth, sample_loc, mode="bilinear", padding_mode="border", align_corners=True)
            h_ray = heightmap + step_z * k_dist + 0.045
            blocker = torch.clamp((h_occ - h_ray) * (3.4 / (0.60 + 0.20 * k_dist)), 0.0, 1.0)
            cast_shadow = torch.maximum(cast_shadow, blocker * (1.0 - 0.052 * k_dist))

        cast_shadow = F.avg_pool2d(cast_shadow, kernel_size=5, stride=1, padding=2)
        crater_ao = torch.clamp(-heightmap * 1.15, 0.0, 0.48)
        shade_mul = (1.0 - 0.62 * cast_shadow) * (1.0 - 0.55 * crater_ao)
        spec_mul = (1.0 - 0.86 * cast_shadow) * (1.0 - 0.72 * crater_ao)
        lit = albedo * (diffuse * shade_mul) + spec_color * (i_spec * spec_mul)
    else:
        lit = albedo * diffuse + spec_color * i_spec

    glare_map = torch.clamp(i_spec, 0.0, 1.0)
    return torch.clamp(lit, 0.0, 1.0), glare_map


def get_multi_hinge_folds(
    seed: int,
    crinkle_depth: float,
    fold_count: int = 1,
    fold_angle_deg: float = 34.0,
) -> List[Tuple[float, float, float, float]]:
    """Return ordered list of 3D hinge folds [(nx, ny, c, theta_rad), ...] in [-1, 1] UV space.

    Outer corner hinges (modes 0..3) are ordered BEFORE global spine/center Z-Fold hinges (modes 4..5)
    so successive 3D Rodrigues rotations stack corner bends cleanly onto folded wings without cracks.
    """
    eff_count = max(0, min(int(fold_count), 4))
    if eff_count == 0 or fold_angle_deg < 2.0:
        return []

    var = ((seed * 2654435761) & 0xFFFF) / 65535.0
    var2 = (((seed >> 4) * 2246822519) & 0xFFFF) / 65535.0
    sub = (seed // 6) & 1

    # Modulate base fold angle with gentle natural variation across folds
    cr_boost = 0.85 + 0.25 * min(max(crinkle_depth, 0.0), 1.0)
    base_deg = max(2.0, min(58.0, float(fold_angle_deg) * (0.88 + 0.14 * cr_boost)))

    def _make_fold(mode_id: int, scale_ang: float, j1: float) -> Tuple[float, float, float, float]:
        ang = math.radians(max(2.0, min(58.0, base_deg * scale_ang + (j1 - 0.5) * 4.5)))
        if mode_id == 0:  # Top-Right corner uplift
            return (0.743, -0.669, 0.65 + (j1 - 0.5) * 0.07, ang)
        if mode_id == 1:  # Bottom-Left corner uplift
            return (-0.743, 0.669, 0.65 + (j1 - 0.5) * 0.07, ang)
        if mode_id == 2:  # Top-Left corner uplift
            return (-0.743, -0.669, 0.66 + (j1 - 0.5) * 0.07, ang * 0.96)
        if mode_id == 3:  # Bottom-Right corner uplift
            return (0.743, 0.669, 0.65 + (j1 - 0.5) * 0.07, ang * 0.98)
        if mode_id == 4:  # Left-wing Z-Fold spine
            return (-0.966, 0.259 if sub == 0 else -0.259, 0.20 + (j1 - 0.5) * 0.06, ang * 0.90)
        # mode_id == 5: Middle Galaxy Z-Fold / Flip
        if sub == 0:
            return (0.966, 0.259, 0.03 + (j1 - 0.5) * 0.07, ang * 0.88)
        return (-0.225, 0.974, 0.02 + (j1 - 0.5) * 0.06, ang * 0.86)

    # Pick unique complementary modes starting from seed % 6
    primary = seed % 6
    corner_cycle = [0, 1, 2, 3]
    rot = seed % 4
    ordered_corners = corner_cycle[rot:] + corner_cycle[:rot]

    chosen_modes: List[int] = [primary]
    # Avoid putting Left-Spine (4) and Vertical-Center (5) adjacent; pair spine/center with corners
    for cm in ordered_corners:
        if len(chosen_modes) >= eff_count:
            break
        if cm not in chosen_modes:
            chosen_modes.append(cm)
    # If fold_count == 4 and primary was a corner, 4 corners work great; if global wasn't used and want a Z-Fold + 3 corners:
    if len(chosen_modes) < eff_count:
        fallback_global = 5 if (seed % 2 == 0) else 4
        if fallback_global not in chosen_modes:
            chosen_modes.append(fallback_global)
    for cm in corner_cycle:
        if len(chosen_modes) >= eff_count:
            break
        if cm not in chosen_modes:
            chosen_modes.append(cm)

    # Sort so local corner bends (0..3) apply BEFORE global spine/center bends (4..5)
    chosen_modes.sort(key=lambda m: (0 if m < 4 else 1, m))

    folds: List[Tuple[float, float, float, float]] = []
    for idx_m, m_id in enumerate(chosen_modes[:eff_count]):
        scale_k = 1.0 if idx_m == len(chosen_modes) - 1 else (0.92 - 0.07 * idx_m)
        jk = ((var * (idx_m + 1) + var2 * (idx_m * 0.37)) % 1.0)
        folds.append(_make_fold(m_id, max(0.68, scale_k), jk))
    return folds


def get_hinge_fold_params(
    seed: int,
    crinkle_depth: float,
    fold_count: int = 1,
    fold_angle_deg: float = 34.0,
) -> Tuple[bool, float, float, float, float]:
    """Return primary 3D hinge fold plane (active, nx, ny, c, theta_rad) for backward compatibility."""
    folds = get_multi_hinge_folds(seed, crinkle_depth, fold_count=fold_count, fold_angle_deg=fold_angle_deg)
    if not folds:
        return (False, 1.0, 0.0, 2.0, 0.0)
    nx, ny, c, theta = folds[0]
    return (True, nx, ny, c, theta)


def get_active_fit_scale(rec: SceneGraphRecipe, num_folds: int) -> float:
    """Consistent viewport pull-back across renderer projection and forward bbox warping."""
    scale = 1.0 - 0.14 * min(rec.physics.camera_tilt_deg / 45.0, 1.0)
    if num_folds >= 2:
        return scale * 0.85
    if num_folds == 1:
        return scale * 0.89
    return scale


def apply_sequential_3d_folds(
    u: torch.Tensor,
    v: torch.Tensor,
    folds: List[Tuple[float, float, float, float]],
    z_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map canonical strip UVs (u, v) in [-1, 1]^2 to 3D surface coords (X, Y, Z) via sequential hinges.

    Each hinge rotates vertices with signed distance d > 0 around its 3D tangent axis t = (-ny, nx, 0),
    creating exact isometric 3D corner triangles and stacked Z-Fold bends without cracks.
    """
    X = u.clone()
    Y = v.clone()
    Z = z_init.clone() if z_init is not None else torch.zeros_like(u)
    hw = 0.012
    inv_2hw = 1.0 / (2.0 * hw)

    for nx, ny, c, theta in folds:
        d = nx * u + ny * v - c
        t = torch.clamp((d + hw) * inv_2hw, 0.0, 1.0)
        w = t * t * (3.0 - 2.0 * t)
        ang = w * theta

        ax = c * nx
        ay = c * ny
        qx = X - ax
        qy = Y - ay

        qt = qx * (-ny) + qy * nx
        qn = qx * nx + qy * ny

        ca = torch.cos(ang)
        sa = torch.sin(ang)
        qn_r = qn * ca + Z * sa
        qz_r = -qn * sa + Z * ca

        X = qt * (-ny) + qn_r * nx + ax
        Y = qt * nx + qn_r * ny + ay
        Z = qz_r

    return X, Y, Z


def _camera_rotation_from_recipe(rec: SceneGraphRecipe) -> torch.Tensor:
    rx = math.radians(rec.camera_pitch_deg)
    ry = math.radians(rec.camera_yaw_deg)
    rz = math.radians(rec.camera_roll_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
    Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
    return Rz @ Ry @ Rx


def project_uv_with_folds(
    u: torch.Tensor,
    v: torch.Tensor,
    folds: List[Tuple[float, float, float, float]],
    R_mat: torch.Tensor,
    fit_scale: float,
    relief_b: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project canonical strip UVs through 3D mountain/flap relief, sequential folds, and pinhole R_mat."""
    z_init = None
    if relief_b is not None:
        uv_q = torch.stack([u, v], dim=-1).view(1, 1, -1, 2)
        h_s = F.grid_sample(relief_b, uv_q, mode="bilinear", padding_mode="border", align_corners=True).view_as(u)
        # Positive blister dome / burst petal sticks OUT toward camera (-Z)
        z_init = -0.056 * h_s
    X, Y, Z = apply_sequential_3d_folds(u, v, folds, z_init=z_init)
    Z_p = 0.64 * Z
    xc = R_mat[0, 0] * X + R_mat[0, 1] * Y + R_mat[0, 2] * Z_p
    yc = R_mat[1, 0] * X + R_mat[1, 1] * Y + R_mat[1, 2] * Z_p
    zc = torch.clamp(R_mat[2, 0] * X + R_mat[2, 1] * Y + R_mat[2, 2] * Z_p + 1.0, min=0.14)
    xs = fit_scale * xc / zc
    ys = fit_scale * yc / zc
    return xs, ys, zc, Z


def pack_batch_folds(
    recipes: List[SceneGraphRecipe],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Pack per-recipe 3D fold lists into padded [B, K_max, 4] tensors plus R_batch [B, 3, 3] and fit_scale [B, 1]."""
    B = len(recipes)
    folds_per_b = [
        get_multi_hinge_folds(
            rec.seed,
            rec.physics.crinkle_depth,
            fold_count=getattr(rec.physics, "fold_count", 1),
            fold_angle_deg=getattr(rec.physics, "fold_angle_deg", 34.0),
        )
        for rec in recipes
    ]
    k_max = max((len(f) for f in folds_per_b), default=0)
    folds_t = torch.zeros((B, k_max, 4), device=device, dtype=torch.float32)
    if k_max > 0:
        folds_t[:, :, 0] = 1.0
    R_list = []
    fs_list = []
    for b, rec in enumerate(recipes):
        for k, f_tuple in enumerate(folds_per_b[b]):
            folds_t[b, k] = torch.tensor(f_tuple, device=device, dtype=torch.float32)
        R_list.append(_camera_rotation_from_recipe(rec))
        fs_list.append(get_active_fit_scale(rec, len(folds_per_b[b])))
    R_batch = torch.stack(R_list, dim=0).to(device)
    fit_scale_b = torch.tensor(fs_list, device=device, dtype=torch.float32).view(B, 1)
    return folds_t, R_batch, fit_scale_b, any(folds_per_b)


def _apply_folds_batched(
    u: torch.Tensor,
    v: torch.Tensor,
    folds_t: torch.Tensor,
    z_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched 3D sequential hinge rotations over [B, N] canonical UVs."""
    X = u.clone()
    Y = v.clone()
    Z = z_init.clone() if z_init is not None else torch.zeros_like(u)
    K = folds_t.shape[1]
    if K == 0:
        return X, Y, Z

    hw = 0.012
    inv_2hw = 1.0 / (2.0 * hw)
    for k in range(K):
        nx = folds_t[:, k, 0:1]
        ny = folds_t[:, k, 1:2]
        c = folds_t[:, k, 2:3]
        theta = folds_t[:, k, 3:4]

        d = nx * u + ny * v - c
        t = torch.clamp((d + hw) * inv_2hw, 0.0, 1.0)
        w = t * t * (3.0 - 2.0 * t)
        ang = w * theta

        ax = c * nx
        ay = c * ny
        qx = X - ax
        qy = Y - ay

        qt = qx * (-ny) + qy * nx
        qn = qx * nx + qy * ny

        ca = torch.cos(ang)
        sa = torch.sin(ang)
        qn_r = qn * ca + Z * sa
        qz_r = -qn * sa + Z * ca

        active_k = torch.abs(theta) > 1e-6
        X = torch.where(active_k, qt * (-ny) + qn_r * nx + ax, X)
        Y = torch.where(active_k, qt * nx + qn_r * ny + ay, Y)
        Z = torch.where(active_k, qz_r, Z)
    return X, Y, Z


def rotate_normals_for_hinge_fold(
    albedo: torch.Tensor,
    normals: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate surface normals across all active 3D hinges in one batched GPU pass."""
    folds_t, _, _, any_active = pack_batch_folds(recipes, device)
    if not any_active:
        return albedo, normals

    B, _, H, W = normals.shape
    N = H * W
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx_b = gx.reshape(1, N).expand(B, N)
    gy_b = gy.reshape(1, N).expand(B, N)

    eps = 0.0025
    X0, Y0, Z0 = _apply_folds_batched(gx_b, gy_b, folds_t)
    Xu, Yu, Zu = _apply_folds_batched(gx_b + eps, gy_b, folds_t)
    Xv, Yv, Zv = _apply_folds_batched(gx_b, gy_b + eps, folds_t)

    du_x, du_y, du_z = Xu - X0, Yu - Y0, Zu - Z0
    inv_du = torch.rsqrt(torch.clamp(du_x * du_x + du_y * du_y + du_z * du_z, min=1e-10))
    eu_x, eu_y, eu_z = du_x * inv_du, du_y * inv_du, du_z * inv_du

    dv_x, dv_y, dv_z = Xv - X0, Yv - Y0, Zv - Z0
    dot_uv = dv_x * eu_x + dv_y * eu_y + dv_z * eu_z
    ov_x = dv_x - dot_uv * eu_x
    ov_y = dv_y - dot_uv * eu_y
    ov_z = dv_z - dot_uv * eu_z
    inv_dv = torch.rsqrt(torch.clamp(ov_x * ov_x + ov_y * ov_y + ov_z * ov_z, min=1e-10))
    ev_x, ev_y, ev_z = ov_x * inv_dv, ov_y * inv_dv, ov_z * inv_dv

    en_x = eu_y * ev_z - eu_z * ev_y
    en_y = eu_z * ev_x - eu_x * ev_z
    en_z = eu_x * ev_y - eu_y * ev_x

    N_x = normals[:, 0].reshape(B, N)
    N_y = normals[:, 1].reshape(B, N)
    N_z = normals[:, 2].reshape(B, N)

    nx_out = N_x * eu_x + N_y * ev_x + N_z * en_x
    ny_out = N_x * eu_y + N_y * ev_y + N_z * en_y
    nz_out = N_x * eu_z + N_y * ev_z + N_z * en_z

    ao_mul = torch.ones_like(gx_b)
    for k in range(folds_t.shape[1]):
        nx = folds_t[:, k, 0:1]
        ny = folds_t[:, k, 1:2]
        c = folds_t[:, k, 2:3]
        theta = folds_t[:, k, 3:4]
        act = (torch.abs(theta) > 1e-6).float()
        d = nx * gx_b + ny * gy_b - c
        ridge = torch.exp(-((d / 0.0065) ** 2)) * act
        sign_t = torch.sign(theta)
        nx_out = nx_out - 0.14 * ridge * nx * sign_t
        ny_out = ny_out - 0.14 * ridge * ny * sign_t
        ao_mul = ao_mul * (1.0 - 0.21 * act * torch.exp(-((d / 0.0085) ** 2)))

    ao_mul = (ao_mul * (1.0 - 0.03 * torch.clamp(-Z0, min=0.0))).view(B, 1, H, W)
    inv_len = torch.rsqrt(torch.clamp(nx_out * nx_out + ny_out * ny_out + nz_out * nz_out, min=1e-6))

    out_normals = torch.stack([nx_out * inv_len, ny_out * inv_len, nz_out * inv_len], dim=1).view(B, 3, H, W)
    out_albedo = torch.clamp(albedo * ao_mul, 0.0, 1.0)
    return out_albedo, out_normals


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


def build_hinge_homographies(
    recipes: List[SceneGraphRecipe],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute flat Side-A and 3D-uplifted Side-B homographies plus per-sample hinge params [B, 5].

    hinge_params[:, :] = (active_flag, nx, ny, c, theta_rad).
    Along the hinge line d = nx*x + ny*y - c = 0, H_fwd_B == H_fwd_A identically (zero seam crack).
    """
    H_fwd_A, H_inv_A = build_perspective_homographies(recipes, device)
    B = len(recipes)
    H_fwd_B = H_fwd_A.clone()
    H_inv_B = H_inv_A.clone()
    hinge_params = torch.zeros((B, 5), device=device, dtype=torch.float32)

    E_z = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

    for b, rec in enumerate(recipes):
        folds = get_multi_hinge_folds(
            rec.seed,
            rec.physics.crinkle_depth,
            fold_count=getattr(rec.physics, "fold_count", 1),
            fold_angle_deg=getattr(rec.physics, "fold_angle_deg", 34.0),
        )
        if not folds:
            continue
        nx, ny, c, theta = folds[0]
        hinge_params[b] = torch.tensor([1.0, nx, ny, c, theta], device=device, dtype=torch.float32)

        scale = 1.0 - 0.14 * min(rec.physics.camera_tilt_deg / 45.0, 1.0)
        h_cpu = H_fwd_A[b].detach().cpu()
        r0 = torch.tensor([h_cpu[0, 0] / scale, h_cpu[1, 0] / scale, h_cpu[2, 0]], dtype=torch.float32)
        r1 = torch.tensor([h_cpu[0, 1] / scale, h_cpu[1, 1] / scale, h_cpu[2, 1]], dtype=torch.float32)
        r2 = torch.linalg.cross(r0, r1)
        R = torch.stack([r0, r1, r2], dim=1)

        # Slight viewport pull-back so lifted 3D flaps stay inside frame borders
        fit_scale = scale * 0.89
        S_fit = torch.diag(torch.tensor([fit_scale, fit_scale, 1.0], dtype=torch.float32))
        H_mat_A_fit = S_fit @ torch.stack([r0, r1, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)], dim=1)
        H_fwd_A[b] = H_mat_A_fit.to(device)
        H_inv_A[b] = torch.linalg.inv(H_mat_A_fit).to(device)

        kx = (math.cos(theta) - 1.0) * nx
        ky = (math.cos(theta) - 1.0) * ny
        # Uplift moves Side B toward camera (-R[:, 2]) so lifted triangles/wings pop off the table in 3D
        kz = -0.64 * math.sin(theta)

        M_fold = torch.tensor([
            [1.0 + kx * nx, kx * ny, -kx * c],
            [ky * nx, 1.0 + ky * ny, -ky * c],
            [kz * nx, kz * ny, -kz * c],
        ], dtype=torch.float32)

        H_mat_B = S_fit @ (R @ M_fold + E_z)
        H_fwd_B[b] = H_mat_B.to(device)
        H_inv_B[b] = torch.linalg.inv(H_mat_B).to(device)

    return H_fwd_A, H_inv_A, H_fwd_B, H_inv_B, hinge_params


def _synthesise_bench_background(B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
    """Create a dark forensic lab / pharmacy inspection bench background in VRAM."""
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    # Subtle radial vignette + fine brushed slate texture
    r2 = (u - 0.5) ** 2 + (v - 0.5) ** 2
    vignette = torch.clamp(1.0 - r2 * 0.9, 0.35, 1.0)
    grain = 0.016 * torch.sin(u * 290.0 + v * 40.0) * torch.cos(v * 240.0)
    base = torch.tensor([0.155, 0.172, 0.198], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    bg = base * vignette + grain
    return bg.expand(B, 3, H, W).clamp(0.0, 1.0)


def _project_uv_with_folds_batched(
    u: torch.Tensor,
    v: torch.Tensor,
    folds_t: torch.Tensor,
    R_batch: torch.Tensor,
    fit_scale_b: torch.Tensor,
    relief_all: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched forward projection of [B, N] canonical UVs through 3D relief + [B, K, 4] folds."""
    B, N = u.shape
    X = u.clone()
    Y = v.clone()
    if relief_all is not None:
        uv_q = torch.stack([u, v], dim=-1).view(B, 1, N, 2)
        h_s = F.grid_sample(relief_all, uv_q, mode="bilinear", padding_mode="border", align_corners=True).view(B, N)
        Z = -0.056 * h_s
    else:
        Z = torch.zeros_like(u)

    K = folds_t.shape[1]
    if K > 0:
        hw = 0.012
        inv_2hw = 1.0 / (2.0 * hw)
        for k in range(K):
            nx = folds_t[:, k, 0:1]
            ny = folds_t[:, k, 1:2]
            c = folds_t[:, k, 2:3]
            theta = folds_t[:, k, 3:4]

            d = nx * u + ny * v - c
            t = torch.clamp((d + hw) * inv_2hw, 0.0, 1.0)
            w = t * t * (3.0 - 2.0 * t)
            ang = w * theta

            ax = c * nx
            ay = c * ny
            qx = X - ax
            qy = Y - ay

            qt = qx * (-ny) + qy * nx
            qn = qx * nx + qy * ny

            ca = torch.cos(ang)
            sa = torch.sin(ang)
            qn_r = qn * ca + Z * sa
            qz_r = -qn * sa + Z * ca

            active_k = (torch.abs(theta) > 1e-6)
            X_new = qt * (-ny) + qn_r * nx + ax
            Y_new = qt * nx + qn_r * ny + ay
            X = torch.where(active_k, X_new, X)
            Y = torch.where(active_k, Y_new, Y)
            Z = torch.where(active_k, qz_r, Z)

    Z_p = 0.64 * Z
    xc = R_batch[:, 0:1, 0] * X + R_batch[:, 0:1, 1] * Y + R_batch[:, 0:1, 2] * Z_p
    yc = R_batch[:, 1:2, 0] * X + R_batch[:, 1:2, 1] * Y + R_batch[:, 1:2, 2] * Z_p
    zc = torch.clamp(R_batch[:, 2:3, 0] * X + R_batch[:, 2:3, 1] * Y + R_batch[:, 2:3, 2] * Z_p + 1.0, min=0.14)
    xs = fit_scale_b * xc / zc
    ys = fit_scale_b * yc / zc
    return xs, ys, zc, Z


def _invert_multi_folds_to_uv_batched(
    B: int,
    H: int,
    W: int,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    folds_t: torch.Tensor,
    R_batch: torch.Tensor,
    fit_scale_b: torch.Tensor,
    device: torch.device,
    relief_all: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full-batch GPU Z-buffer scatter + hierarchical 2x2 Newton inversion for all B images at once."""
    Ng_w, Ng_h = 224, 156
    ug = torch.linspace(-0.94, 0.94, Ng_w, device=device, dtype=torch.float32)
    vg = torch.linspace(-0.90, 0.90, Ng_h, device=device, dtype=torch.float32)
    mv, mu = torch.meshgrid(vg, ug, indexing="ij")
    N_pts = Ng_w * Ng_h
    mu_b = mu.reshape(1, N_pts).expand(B, N_pts)
    mv_b = mv.reshape(1, N_pts).expand(B, N_pts)

    xs_f, ys_f, zc_f, _ = _project_uv_with_folds_batched(mu_b, mv_b, folds_t, R_batch, fit_scale_b, relief_all)

    Wc, Hc = 160, 112
    N_cell = Hc * Wc
    cx = torch.floor((xs_f + 1.0) * 0.5 * (Wc - 1) + 0.5).to(torch.int64)
    cy = torch.floor((ys_f + 1.0) * 0.5 * (Hc - 1) + 0.5).to(torch.int64)
    in_b = (cx >= 0) & (cx < Wc) & (cy >= 0) & (cy < Hc)

    lin = torch.where(in_b, cy * Wc + cx, N_cell)
    zc_m = torch.where(in_b, zc_f, 1e9)

    min_z = torch.full((B, N_cell + 1), 1e9, device=device, dtype=torch.float32)
    min_z.scatter_reduce_(1, lin, zc_m, reduce="amin", include_self=True)

    win = in_b & (zc_f <= min_z.gather(1, lin) + 1e-6)
    win_lin = torch.where(win, lin, N_cell)

    seed_u = torch.zeros((B, N_cell + 1), device=device, dtype=torch.float32)
    seed_v = torch.zeros((B, N_cell + 1), device=device, dtype=torch.float32)
    seed_u.scatter_(1, win_lin, mu_b)
    seed_v.scatter_(1, win_lin, mv_b)

    su_c = seed_u[:, :N_cell].view(B, 1, Hc, Wc)
    sv_c = seed_v[:, :N_cell].view(B, 1, Hc, Wc)
    vc = (min_z[:, :N_cell] < 1e8).view(B, 1, Hc, Wc).float()

    # Expand 2-ring empty neighbors only (keeps hit Z-buffer cells exact for overhang clarity)
    for _ in range(2):
        cnt = F.avg_pool2d(vc, kernel_size=3, stride=1, padding=1) * 9.0
        nbr_u = F.avg_pool2d(su_c * vc, kernel_size=3, stride=1, padding=1) * 9.0 / torch.clamp(cnt, min=1e-5)
        nbr_v = F.avg_pool2d(sv_c * vc, kernel_size=3, stride=1, padding=1) * 9.0 / torch.clamp(cnt, min=1e-5)
        fill = (vc < 0.5) & (cnt > 0.5)
        su_c = torch.where(fill, nbr_u, su_c)
        sv_c = torch.where(fill, nbr_v, sv_c)
        vc = torch.where(fill, torch.ones_like(vc), vc)

    # Half-resolution (H//2, W//2) 2x2 Newton refinement (2 iterations -> <0.01 px error)
    Hh, Wh = H // 2, W // 2
    gx_h = torch.linspace(-1.0, 1.0, Wh, device=device, dtype=torch.float32)
    gy_h = torch.linspace(-1.0, 1.0, Hh, device=device, dtype=torch.float32)
    ty_h, tx_h = torch.meshgrid(gy_h, gx_h, indexing="ij")
    tx_hf = tx_h.reshape(1, Hh * Wh).expand(B, Hh * Wh)
    ty_hf = ty_h.reshape(1, Hh * Wh).expand(B, Hh * Wh)

    u_h = F.interpolate(su_c, size=(Hh, Wh), mode="nearest").view(B, Hh * Wh)
    v_h = F.interpolate(sv_c, size=(Hh, Wh), mode="nearest").view(B, Hh * Wh)
    supp_h = F.interpolate(vc, size=(Hh, Wh), mode="nearest").view(B, Hh * Wh) > 0.5

    h_fd = 0.0022
    for _ in range(2):
        fx, fy, _, _ = _project_uv_with_folds_batched(u_h, v_h, folds_t, R_batch, fit_scale_b, relief_all)
        fxu, fyu, _, _ = _project_uv_with_folds_batched(u_h + h_fd, v_h, folds_t, R_batch, fit_scale_b, relief_all)
        fxv, fyv, _, _ = _project_uv_with_folds_batched(u_h, v_h + h_fd, folds_t, R_batch, fit_scale_b, relief_all)

        j00 = (fxu - fx) / h_fd
        j10 = (fyu - fy) / h_fd
        j01 = (fxv - fx) / h_fd
        j11 = (fyv - fy) / h_fd
        det = j00 * j11 - j01 * j10
        safe_det = torch.where(torch.abs(det) < 0.08, torch.where(det >= 0, 0.08, -0.08), det)
        rx = tx_hf - fx
        ry = ty_hf - fy
        du = torch.clamp((j11 * rx - j01 * ry) / safe_det, -0.04, 0.04) * supp_h
        dv = torch.clamp((-j10 * rx + j00 * ry) / safe_det, -0.04, 0.04) * supp_h
        u_h = torch.clamp(u_h + du, -1.12, 1.12)
        v_h = torch.clamp(v_h + dv, -1.12, 1.12)

    # Full-resolution (H, W) fast quasi-Newton polish reusing converged half-res Jacobian (1 eval instead of 4)
    jac_h = torch.stack([j00, j01, j10, j11, safe_det], dim=1).view(B, 5, Hh, Wh)
    jac_f = F.interpolate(jac_h, size=(H, W), mode="nearest").view(B, 5, H * W)
    j00_f, j01_f, j10_f, j11_f, det_f = jac_f[:, 0], jac_f[:, 1], jac_f[:, 2], jac_f[:, 3], jac_f[:, 4]

    u_f = F.interpolate(u_h.view(B, 1, Hh, Wh), size=(H, W), mode="nearest").view(B, H * W)
    v_f = F.interpolate(v_h.view(B, 1, Hh, Wh), size=(H, W), mode="nearest").view(B, H * W)
    supp_f = F.interpolate(supp_h.float().view(B, 1, Hh, Wh), size=(H, W), mode="nearest").view(B, H * W) > 0.5
    tx_ff = grid_x.reshape(1, H * W).expand(B, H * W)
    ty_ff = grid_y.reshape(1, H * W).expand(B, H * W)

    fx, fy, _, z_solved = _project_uv_with_folds_batched(u_f, v_f, folds_t, R_batch, fit_scale_b, relief_all)
    rx = tx_ff - fx
    ry = ty_ff - fy
    u_f = torch.clamp(u_f + torch.clamp((j11_f * rx - j01_f * ry) / det_f, -0.025, 0.025) * supp_f, -1.12, 1.12)
    v_f = torch.clamp(v_f + torch.clamp((-j10_f * rx + j00_f * ry) / det_f, -0.025, 0.025) * supp_f, -1.12, 1.12)

    out_uv = torch.where(
        supp_f.unsqueeze(-1),
        torch.stack([u_f, v_f], dim=-1),
        torch.full((B, H * W, 2), -2.0, device=device, dtype=torch.float32),
    ).view(B, H, W, 2)
    lift_z = torch.where(supp_f, torch.clamp(-z_solved, min=0.0), torch.zeros_like(z_solved)).view(B, 1, H, W)
    return out_uv, lift_z


def _invert_multi_folds_to_uv(
    H: int,
    W: int,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    folds: List[Tuple[float, float, float, float]],
    R_mat: torch.Tensor,
    fit_scale: float,
    device: torch.device,
    relief_b: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert sequential multi-fold + 3D blister dome projection via coarse GPU Z-buffer + 3 Newton steps.

    Returns (src_uv [H, W, 2], lift_z [H, W], valid_support [H, W]).
    """
    Ng_w, Ng_h = 320, 224
    ug = torch.linspace(-0.94, 0.94, Ng_w, device=device, dtype=torch.float32)
    vg = torch.linspace(-0.90, 0.90, Ng_h, device=device, dtype=torch.float32)
    mv, mu = torch.meshgrid(vg, ug, indexing="ij")
    mu_f = mu.reshape(-1)
    mv_f = mv.reshape(-1)

    xs_f, ys_f, zc_f, _ = project_uv_with_folds(mu_f, mv_f, folds, R_mat, fit_scale, relief_b=relief_b)

    Wc, Hc = 208, 144
    cx = torch.floor((xs_f + 1.0) * 0.5 * (Wc - 1) + 0.5).to(torch.int64)
    cy = torch.floor((ys_f + 1.0) * 0.5 * (Hc - 1) + 0.5).to(torch.int64)
    in_b = (cx >= 0) & (cx < Wc) & (cy >= 0) & (cy < Hc)

    lin = cy[in_b] * Wc + cx[in_b]
    zc_v = zc_f[in_b]
    mu_v = mu_f[in_b]
    mv_v = mv_f[in_b]

    min_z = torch.full((Hc * Wc,), 1e9, device=device, dtype=torch.float32)
    if lin.numel() > 0:
        min_z.scatter_reduce_(0, lin, zc_v, reduce="amin", include_self=True)

    win = zc_v <= (min_z[lin] + 1e-6)
    seed_u = torch.zeros((Hc * Wc,), device=device, dtype=torch.float32)
    seed_v = torch.zeros((Hc * Wc,), device=device, dtype=torch.float32)
    win_lin = lin[win]
    seed_u[win_lin] = mu_v[win]
    seed_v[win_lin] = mv_v[win]

    su_c = seed_u.view(1, 1, Hc, Wc)
    sv_c = seed_v.view(1, 1, Hc, Wc)
    vc = (min_z < 1e8).view(1, 1, Hc, Wc).float()

    # Expand 2-ring empty neighbors only (never alters hit coarse Z-buffer cells, keeps sharp overhangs)
    for _ in range(2):
        cnt = F.avg_pool2d(vc, kernel_size=3, stride=1, padding=1) * 9.0
        nbr_u = F.avg_pool2d(su_c * vc, kernel_size=3, stride=1, padding=1) * 9.0 / torch.clamp(cnt, min=1e-5)
        nbr_v = F.avg_pool2d(sv_c * vc, kernel_size=3, stride=1, padding=1) * 9.0 / torch.clamp(cnt, min=1e-5)
        fill = (vc < 0.5) & (cnt > 0.5)
        su_c = torch.where(fill, nbr_u, su_c)
        sv_c = torch.where(fill, nbr_v, sv_c)
        vc = torch.where(fill, torch.ones_like(vc), vc)

    su_full = F.interpolate(su_c, size=(H, W), mode="nearest")[0, 0]
    sv_full = F.interpolate(sv_c, size=(H, W), mode="nearest")[0, 0]
    supp = F.interpolate(vc, size=(H, W), mode="nearest")[0, 0] > 0.5

    u_cur = su_full[supp]
    v_cur = sv_full[supp]
    tx = grid_x[supp]
    ty = grid_y[supp]

    h_fd = 0.0022
    for _ in range(3):
        fx, fy, _, _ = project_uv_with_folds(u_cur, v_cur, folds, R_mat, fit_scale, relief_b=relief_b)
        fxu, fyu, _, _ = project_uv_with_folds(u_cur + h_fd, v_cur, folds, R_mat, fit_scale, relief_b=relief_b)
        fxv, fyv, _, _ = project_uv_with_folds(u_cur, v_cur + h_fd, folds, R_mat, fit_scale, relief_b=relief_b)

        j00 = (fxu - fx) / h_fd
        j10 = (fyu - fy) / h_fd
        j01 = (fxv - fx) / h_fd
        j11 = (fyv - fy) / h_fd

        det = j00 * j11 - j01 * j10
        safe_det = torch.where(torch.abs(det) < 0.08, torch.where(det >= 0, 0.08, -0.08), det)
        rx = tx - fx
        ry = ty - fy
        du = torch.clamp((j11 * rx - j01 * ry) / safe_det, -0.035, 0.035)
        dv = torch.clamp((-j10 * rx + j00 * ry) / safe_det, -0.035, 0.035)
        u_cur = torch.clamp(u_cur + du, -1.12, 1.12)
        v_cur = torch.clamp(v_cur + dv, -1.12, 1.12)

    _, _, _, z_solved = project_uv_with_folds(u_cur, v_cur, folds, R_mat, fit_scale, relief_b=relief_b)

    out_uv = torch.full((H, W, 2), -2.0, device=device, dtype=torch.float32)
    out_uv[supp] = torch.stack([u_cur, v_cur], dim=-1)
    lift_z = torch.zeros((H, W), device=device, dtype=torch.float32)
    lift_z[supp] = torch.clamp(-z_solved, min=0.0)
    return out_uv, lift_z, supp.float()


def apply_camera_and_sensor_degradation(
    lit_rgb: torch.Tensor,
    glare_map: torch.Tensor,
    normals: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    H_inv: torch.Tensor,
    device: torch.device,
    strip_alpha: Optional[torch.Tensor] = None,
    H_inv_b: Optional[torch.Tensor] = None,
    hinge_params: Optional[torch.Tensor] = None,
    heightmap: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply batched perspective homography & multi-fold 3D solver, motion blur, CA & noise."""
    B, _, H, W = lit_rgb.shape

    if strip_alpha is None:
        u0 = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
        v0 = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
        strip_alpha = ((u0 >= 0.088) & (u0 <= 0.912) & (v0 >= 0.108) & (v0 <= 0.892)).float().expand(B, 1, H, W)

    # 1. Perspective + Sequential Multi-Fold 3D Camera Projection
    gx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    ones = torch.ones_like(grid_x)
    cam_pts = torch.stack([grid_x, grid_y, ones], dim=-1).view(1, H * W, 3).expand(B, H * W, 3)

    src_homog = torch.bmm(cam_pts, H_inv.transpose(1, 2))  # [B, H*W, 3]
    z = torch.where(torch.abs(src_homog[..., 2:3]) < 1e-4, torch.full_like(src_homog[..., 2:3], 1e-4), src_homog[..., 2:3])
    src_uv = (src_homog[..., :2] / z).view(B, H, W, 2)

    folds_per_b = [
        get_multi_hinge_folds(
            rec.seed,
            rec.physics.crinkle_depth,
            fold_count=getattr(rec.physics, "fold_count", 1),
            fold_angle_deg=getattr(rec.physics, "fold_angle_deg", 34.0),
        )
        for rec in recipes
    ]

    has_relief = heightmap is not None and any(r.physics.camera_tilt_deg >= 3.0 for r in recipes)
    if any(folds_per_b) or has_relief:
        relief_all = (
            F.avg_pool2d(F.avg_pool2d(heightmap, kernel_size=7, stride=1, padding=3), kernel_size=7, stride=1, padding=3)
            if heightmap is not None
            else None
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).view(1, H, W, 2).expand(B, H, W, 2)
        k_max = max((len(f) for f in folds_per_b), default=0)
        folds_t = torch.zeros((B, k_max, 4), device=device, dtype=torch.float32)
        if k_max > 0:
            folds_t[:, :, 0] = 1.0
        R_list = []
        fs_list = []
        for b, rec in enumerate(recipes):
            for k, f_tuple in enumerate(folds_per_b[b]):
                folds_t[b, k] = torch.tensor(f_tuple, device=device, dtype=torch.float32)
            R_list.append(_camera_rotation_from_recipe(rec))
            fs_list.append(get_active_fit_scale(rec, len(folds_per_b[b])))
        R_batch = torch.stack(R_list, dim=0).to(device)
        fit_scale_b = torch.tensor(fs_list, device=device, dtype=torch.float32).view(B, 1)

        solved_uv, lift_map = _invert_multi_folds_to_uv_batched(
            B, H, W, grid_x, grid_y, folds_t, R_batch, fit_scale_b, device, relief_all=relief_all
        )

        warped_strip = F.grid_sample(lit_rgb, solved_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped_alpha = F.grid_sample(strip_alpha, solved_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped_glare = F.grid_sample(glare_map, solved_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped_normals = F.grid_sample(normals, solved_uv, mode="bilinear", padding_mode="border", align_corners=True)

        lift_masked = lift_map * warped_alpha
        shadow_accum = torch.zeros_like(warped_alpha)
        for ox, oy, thresh, wt in [
            (0.014, 0.018, 0.0, 0.72),
            (0.020, 0.038, 0.03, 0.72),
            (0.030, 0.078, 0.12, 0.82),
            (0.044, 0.124, 0.22, 0.75),
        ]:
            sh_g = base_grid - torch.tensor([ox, oy], device=device, dtype=torch.float32).view(1, 1, 1, 2)
            sa = F.grid_sample(warped_alpha, sh_g, mode="bilinear", padding_mode="zeros", align_corners=True)
            if thresh > 0.0:
                sh = F.grid_sample(lift_masked, sh_g, mode="bilinear", padding_mode="zeros", align_corners=True)
                w_layer = torch.clamp(sh / thresh, 0.0, 1.0) * wt
            else:
                w_layer = wt
            shadow_accum = torch.maximum(shadow_accum, sa * w_layer)

        shadow_alpha = F.avg_pool2d(torch.clamp(shadow_accum, 0.0, 1.0), kernel_size=11, stride=1, padding=5)
    else:
        warped_strip = F.grid_sample(lit_rgb, src_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped_alpha = F.grid_sample(strip_alpha, src_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped_glare = F.grid_sample(glare_map, src_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        warped_normals = F.grid_sample(normals, src_uv, mode="bilinear", padding_mode="border", align_corners=True)

        # Soft drop shadow shifted slightly down-right on bench
        shadow_uv = src_uv - torch.tensor([0.022, 0.028], device=device, dtype=torch.float32).view(1, 1, 1, 2)
        shadow_alpha = F.grid_sample(strip_alpha, shadow_uv, mode="bilinear", padding_mode="zeros", align_corners=True)
        shadow_alpha = F.avg_pool2d(shadow_alpha, kernel_size=9, stride=1, padding=4)

    bench = _synthesise_bench_background(B, H, W, device)
    bench_shadowed = bench * (1.0 - 0.78 * shadow_alpha * (1.0 - warped_alpha))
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
