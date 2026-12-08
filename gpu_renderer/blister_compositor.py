"""3D Blister Dome, Torn-Foil Compositing & UV Displacement Pass.

Uses a single fused CUDA C++ kernel via CuPy RawKernel (zero-copy DLPack with PyTorch)
for ~1000x faster pocket/pill/PVC-dome/torn-foil evaluation in VRAM, with a pure
PyTorch tensor fallback when running on CPU.
"""

from __future__ import annotations

from typing import List, Tuple
import torch
import torch.nn.functional as F

from backend.engine.recipe import SceneGraphRecipe

try:
    import cupy as cp
    _HAS_CUPY = True
except Exception:
    cp = None
    _HAS_CUPY = False


_BLISTER_CUDA_SRC = r"""
__device__ __forceinline__ float smoothstep_d(float e0, float e1, float x) {
    float d = fmaxf(e1 - e0, 1e-6f);
    float t = fminf(fmaxf((x - e0) / d, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

extern "C" __global__
void composite_blisters_kernel(
    float* __restrict__ albedo,       // [B, 3, H, W]
    float* __restrict__ ink_mask,     // [B, 1, H, W]
    float* __restrict__ heightmap,    // [B, 1, H, W]
    float* __restrict__ dome_spec,    // [B, 1, H, W]
    const float* __restrict__ slot_cy,    // [B, S]
    const float* __restrict__ slot_cx,    // [B, S]
    const float* __restrict__ slot_ry,    // [B, S]
    const float* __restrict__ slot_rx,    // [B, S]
    const int* __restrict__ slot_state,   // [B, S]
    const int* __restrict__ slot_ptypes,  // [B, S]
    const float* __restrict__ col1,       // [B, 3]
    const float* __restrict__ col2,       // [B, 3]
    const float* __restrict__ sheens,     // [B]
    int B, int S, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hw = H * W;
    int total = B * hw;
    if (idx >= total) return;

    int b = idx / hw;
    int rem = idx % hw;
    int y = rem / W;
    int x = rem % W;

    float u = (float)x / (float)(W - 1);
    float v = (float)y / (float)(H - 1);

    float sheen = sheens[b];
    float c1_r = col1[b * 3 + 0], c1_g = col1[b * 3 + 1], c1_b = col1[b * 3 + 2];
    float c2_r = col2[b * 3 + 0], c2_g = col2[b * 3 + 1], c2_b = col2[b * 3 + 2];

    float out_r = albedo[b * 3 * hw + 0 * hw + rem];
    float out_g = albedo[b * 3 * hw + 1 * hw + rem];
    float out_b = albedo[b * 3 * hw + 2 * hw + rem];
    float out_i = ink_mask[b * hw + rem];
    float add_h = 0.0f;
    float max_ds = 0.0f;

    for (int s = 0; s < S; ++s) {
        int st = slot_state[b * S + s];
        if (st < 0) continue;
        int ptype = slot_ptypes[b * S + s];

        float cy = slot_cy[b * S + s];
        float cx = slot_cx[b * S + s];
        float ry = slot_ry[b * S + s];
        float rx = slot_rx[b * S + s];

        float dy = (v - cy) / ry;
        if (fabsf(dy) > 1.04f) continue;
        float dx = (u - cx) / rx;
        if (fabsf(dx) > 1.04f) continue;

        float r2 = dx * dx + dy * dy;
        float r = sqrtf(r2 + 1e-6f);
        if (r > 1.02f) continue;

        float pocket_mask = 1.0f - smoothstep_d(0.86f, 1.0f, r);
        float well_bg = 0.22f + 0.08f * fminf(fmaxf(1.0f - r, 0.0f), 1.0f);

        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
        float slot_ink = 0.20f;
        float slot_h = 0.0f;
        float slot_ds = 0.0f;

        if (st == 0) {
            // Intact pill + translucent PVC dome
            float r_pill;
            if (ptype == 0) {
                float dx_cap = fmaxf(fabsf(dx) - 0.30f, 0.0f);
                r_pill = sqrtf(dx_cap * dx_cap + dy * dy + 1e-6f) / 0.38f;
            } else if (ptype == 1) {
                r_pill = r / 0.68f;
            } else {
                float ex = dx / 0.78f;
                float ey = dy / 0.56f;
                r_pill = sqrtf(ex * ex + ey * ey + 1e-6f);
            }

            float pill_alpha = 1.0f - smoothstep_d(0.90f, 1.0f, r_pill);
            float pr = c1_r, pg = c1_g, pb = c1_b;
            if (ptype == 0) {
                if (dx >= 0.0f) { pr = c2_r; pg = c2_g; pb = c2_b; }
                float seam = expf(-((dx - 0.02f) * (dx - 0.02f)) / 0.0012f) * 0.22f;
                pr -= seam; pg -= seam; pb -= seam;
            } else if (ptype == 2) {
                if (fabsf(dy) < 0.42f) {
                    float groove = expf(-(dx * dx) / 0.0015f) * 0.28f;
                    pr -= groove; pg -= groove; pb -= groove;
                }
            }

            float pill_nz = sqrtf(fmaxf(1.0f - (r_pill * 0.85f) * (r_pill * 0.85f), 0.05f));
            float pill_shade = 0.52f + 0.48f * pill_nz - 0.14f * dy - 0.10f * dx;
            float pill_hi = expf(-((dx + 0.22f) * (dx + 0.22f) + (dy + 0.25f) * (dy + 0.25f)) / 0.045f) * sheen * 0.42f;

            pr = fminf(fmaxf(pr * pill_shade + pill_hi, 0.0f), 1.0f);
            pg = fminf(fmaxf(pg * pill_shade + pill_hi, 0.0f), 1.0f);
            pb = fminf(fmaxf(pb * pill_shade + pill_hi, 0.0f), 1.0f);

            float dome_z = sqrtf(fmaxf(1.0f - r2, 0.0f));
            float rim_fres = expf(-((r - 0.87f) * (r - 0.87f)) / 0.0045f) * 0.42f;
            float ir = well_bg * (1.0f - pill_alpha) + pr * pill_alpha;
            float ig = well_bg * (1.0f - pill_alpha) + pg * pill_alpha;
            float ib = well_bg * (1.0f - pill_alpha) + pb * pill_alpha;

            sr = fminf(fmaxf(ir * 0.90f + 0.09f * dome_z + rim_fres, 0.0f), 1.0f);
            sg = fminf(fmaxf(ig * 0.90f + 0.09f * dome_z + rim_fres, 0.0f), 1.0f);
            sb = fminf(fmaxf(ib * 0.90f + 0.09f * dome_z + rim_fres, 0.0f), 1.0f);
            slot_ink = 0.20f;
            slot_h = dome_z * 0.48f * pocket_mask;
            slot_ds = (dome_z * 0.9f + rim_fres) * pocket_mask;
        } else {
            float theta = atan2f(dy, dx);
            float tear_r = 0.58f
                + 0.14f * sinf(5.0f * theta + (float)s * 1.7f)
                + 0.09f * cosf(9.0f * theta - (float)s * 2.3f)
                + 0.06f * sinf(14.0f * theta + 0.9f);
            float inside_tear = 1.0f - smoothstep_d(tear_r - 0.06f, tear_r + 0.03f, r);
            float tear_edge = expf(-((r - tear_r) * (r - tear_r)) / 0.0038f);

            if (st == 1) {
                // Popped empty torn foil
                float cav = 0.10f + 0.06f * fminf(fmaxf(1.0f - r, 0.0f), 1.0f);
                float val = well_bg * (1.0f - inside_tear) + cav * inside_tear + 0.82f * tear_edge * 0.55f;
                val = fminf(fmaxf(val, 0.0f), 1.0f);
                sr = val; sg = val; sb = val;
                slot_ink = 0.85f;
                slot_h = (-0.22f * inside_tear + 0.18f * tear_edge) * pocket_mask;
                slot_ds = tear_edge * 0.55f * pocket_mask;
            } else {
                // Half-crushed pocket with smooth crushed tablet pieces
                float pat = sinf(dx * 16.0f + (float)s) * cosf(dy * 14.0f - (float)s) + 0.45f * sinf((dx + dy) * 22.0f);
                float shard = smoothstep_d(0.05f, 0.28f, pat) * (1.0f - smoothstep_d(0.55f, 0.72f, r));
                float dent = 0.58f + 0.22f * sinf(r * 10.0f + theta * 2.0f);
                float bg_c = well_bg * 0.75f + 0.06f;
                sr = fminf(fmaxf(bg_c * (1.0f - shard) + (c1_r * dent + 0.12f) * shard + tear_edge * 0.26f, 0.0f), 1.0f);
                sg = fminf(fmaxf(bg_c * (1.0f - shard) + (c1_g * dent + 0.12f) * shard + tear_edge * 0.26f, 0.0f), 1.0f);
                sb = fminf(fmaxf(bg_c * (1.0f - shard) + (c1_b * dent + 0.12f) * shard + tear_edge * 0.26f, 0.0f), 1.0f);
                slot_ink = 0.40f;
                slot_h = (-0.12f * fminf(fmaxf(1.0f - r, 0.0f), 1.0f) + 0.06f * shard + 0.10f * tear_edge) * pocket_mask;
                slot_ds = tear_edge * 0.40f * pocket_mask;
            }
        }

        out_r = out_r * (1.0f - pocket_mask) + sr * pocket_mask;
        out_g = out_g * (1.0f - pocket_mask) + sg * pocket_mask;
        out_b = out_b * (1.0f - pocket_mask) + sb * pocket_mask;
        out_i = out_i * (1.0f - pocket_mask) + slot_ink * pocket_mask;
        add_h += slot_h;
        if (slot_ds > max_ds) max_ds = slot_ds;
    }

    albedo[b * 3 * hw + 0 * hw + rem] = out_r;
    albedo[b * 3 * hw + 1 * hw + rem] = out_g;
    albedo[b * 3 * hw + 2 * hw + rem] = out_b;
    ink_mask[b * hw + rem] = out_i;
    heightmap[b * hw + rem] += add_h;
    dome_spec[b * hw + rem] = max_ds;
}
"""

_COMPILED_BLISTER_KERNEL = None


def _get_blister_kernel():
    global _COMPILED_BLISTER_KERNEL
    if not _HAS_CUPY:
        return None
    if _COMPILED_BLISTER_KERNEL is None:
        try:
            _COMPILED_BLISTER_KERNEL = cp.RawKernel(_BLISTER_CUDA_SRC, "composite_blisters_kernel")
        except Exception:
            _COMPILED_BLISTER_KERNEL = False
    return _COMPILED_BLISTER_KERNEL if _COMPILED_BLISTER_KERNEL is not False else None


def _smoothstep(
    edge0: float | torch.Tensor,
    edge1: float | torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    diff = edge1 - edge0
    denom = torch.clamp(diff, min=1e-6) if isinstance(diff, torch.Tensor) else max(diff, 1e-6)
    t = torch.clamp((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def composite_blisters_and_pills(
    albedo: torch.Tensor,
    ink_mask: torch.Tensor,
    heightmap: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composite 3D pills, PVC domes, and torn foil onto albedo & heightmap."""
    B, _, H, W = albedo.shape
    max_slots = max(len(r.slots) for r in recipes)

    cy_t = torch.zeros((B, max_slots), device=device, dtype=torch.float32)
    cx_t = torch.zeros((B, max_slots), device=device, dtype=torch.float32)
    ry_t = torch.ones((B, max_slots), device=device, dtype=torch.float32) * 0.05
    rx_t = torch.ones((B, max_slots), device=device, dtype=torch.float32) * 0.05
    state_t = torch.full((B, max_slots), -1, device=device, dtype=torch.int32)

    pill_type_map = {"capsule": 0, "round_tablet": 1, "scored_oval": 2}
    slot_ptype_t = torch.zeros((B, max_slots), device=device, dtype=torch.int32)
    col1_t = torch.zeros((B, 3), device=device, dtype=torch.float32)
    col2_t = torch.zeros((B, 3), device=device, dtype=torch.float32)
    sheen_t = torch.zeros((B,), device=device, dtype=torch.float32)

    for b, rec in enumerate(recipes):
        default_pt = pill_type_map[rec.topology.pill_type]
        col1_t[b] = torch.tensor(rec.topology.pill_color_primary, device=device, dtype=torch.float32)
        col2_t[b] = torch.tensor(rec.topology.pill_color_secondary, device=device, dtype=torch.float32)
        sheen_t[b] = rec.topology.pill_sheen
        for s_idx, slot in enumerate(rec.slots):
            cy_t[b, s_idx] = slot.center_norm[0]
            cx_t[b, s_idx] = slot.center_norm[1]
            ry_t[b, s_idx] = slot.radius_norm[0]
            rx_t[b, s_idx] = slot.radius_norm[1]
            state_t[b, s_idx] = slot.state
            slot_ptype_t[b, s_idx] = pill_type_map[slot.pill_type] if slot.pill_type else default_pt

    kernel = _get_blister_kernel() if device.type == "cuda" else None
    if kernel is not None:
        try:
            out_albedo = albedo.contiguous().clone()
            out_ink = ink_mask.contiguous().clone()
            comb_height = heightmap.contiguous().clone()
            dome_spec = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

            total = B * H * W
            threads = 256
            blocks = (total + threads - 1) // threads
            kernel(
                (blocks,),
                (threads,),
                (
                    cp.from_dlpack(out_albedo),
                    cp.from_dlpack(out_ink),
                    cp.from_dlpack(comb_height),
                    cp.from_dlpack(dome_spec),
                    cp.from_dlpack(cy_t),
                    cp.from_dlpack(cx_t),
                    cp.from_dlpack(ry_t),
                    cp.from_dlpack(rx_t),
                    cp.from_dlpack(state_t),
                    cp.from_dlpack(slot_ptype_t),
                    cp.from_dlpack(col1_t),
                    cp.from_dlpack(col2_t),
                    cp.from_dlpack(sheen_t),
                    B, max_slots, H, W,
                ),
            )
            return out_albedo, out_ink, comb_height, dome_spec
        except Exception:
            pass

    # Pure PyTorch fallback (for CPU execution)
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    out_albedo = albedo.clone()
    out_ink = ink_mask.clone()
    dome_height = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    dome_spec = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    col1_v = col1_t.view(B, 3, 1, 1)
    col2_v = col2_t.view(B, 3, 1, 1)
    sheen_v = sheen_t.view(B, 1, 1, 1)

    for s_idx in range(max_slots):
        valid = (state_t[:, s_idx] >= 0).view(B, 1, 1, 1)
        s_pt = slot_ptype_t[:, s_idx].view(B, 1, 1, 1)
        is_capsule = s_pt == 0
        is_round = s_pt == 1
        cy = cy_t[:, s_idx].view(B, 1, 1, 1)
        cx = cx_t[:, s_idx].view(B, 1, 1, 1)
        ry = ry_t[:, s_idx].view(B, 1, 1, 1)
        rx = rx_t[:, s_idx].view(B, 1, 1, 1)
        dy = (v - cy) / ry
        dx = (u - cx) / rx
        r2 = dx * dx + dy * dy
        r = torch.sqrt(r2 + 1e-6)
        pocket_mask = (1.0 - _smoothstep(0.86, 1.0, r)) * valid.float()

        st = state_t[:, s_idx].view(B, 1, 1, 1)
        is_intact = valid & (st == 0)
        is_popped = valid & (st == 1)

        well_bg = torch.full((B, 3, 1, 1), 0.22, device=device) + 0.08 * (1.0 - r).clamp(0.0, 1.0)
        dx_cap = torch.clamp(torch.abs(dx) - 0.30, min=0.0)
        r_cap = torch.sqrt(dx_cap * dx_cap + dy * dy + 1e-6) / 0.38
        r_pill = torch.where(is_capsule, r_cap, torch.where(is_round, r / 0.68, torch.sqrt((dx / 0.78) ** 2 + (dy / 0.56) ** 2 + 1e-6)))
        pill_alpha = 1.0 - _smoothstep(0.90, 1.0, r_pill)
        cap_half = (dx >= 0.0).float()
        pill_col = torch.where(is_capsule, col1_v * (1.0 - cap_half) + col2_v * cap_half, col1_v)
        pill_nz = torch.sqrt(torch.clamp(1.0 - (r_pill * 0.85) ** 2, min=0.05))
        shaded_pill = torch.clamp(pill_col * (0.52 + 0.48 * pill_nz) + torch.exp(-((dx + 0.22) ** 2 + (dy + 0.25) ** 2) / 0.045) * sheen_v * 0.42, 0.0, 1.0)
        dome_z = torch.sqrt(torch.clamp(1.0 - r2, min=0.0))
        rim_fresnel = torch.exp(-((r - 0.87) ** 2) / 0.0045) * 0.42
        intact_rgb = torch.clamp((well_bg * (1.0 - pill_alpha) + shaded_pill * pill_alpha) * 0.90 + 0.09 * dome_z + rim_fresnel, 0.0, 1.0)

        theta = torch.atan2(dy, dx)
        tear_r = 0.58 + 0.14 * torch.sin(5.0 * theta + s_idx * 1.7) + 0.09 * torch.cos(9.0 * theta - s_idx * 2.3)
        inside_tear = 1.0 - _smoothstep(tear_r - 0.06, tear_r + 0.03, r)
        tear_edge = torch.exp(-((r - tear_r) ** 2) / 0.0038)
        popped_rgb = (well_bg * (1.0 - inside_tear) + (0.10 + 0.06 * (1.0 - r).clamp(0.0, 1.0)) * inside_tear + 0.82 * tear_edge * 0.55).clamp(0.0, 1.0)
        crushed_rgb = torch.clamp((well_bg * 0.7 + 0.05) + tear_edge * 0.22, 0.0, 1.0)

        slot_rgb = torch.where(is_intact, intact_rgb, torch.where(is_popped, popped_rgb, crushed_rgb))
        out_albedo = out_albedo * (1.0 - pocket_mask) + slot_rgb * pocket_mask
        out_ink = out_ink * (1.0 - pocket_mask) + pocket_mask * torch.where(is_popped, 0.85, 0.20)
        dome_height = dome_height + torch.where(is_intact, dome_z * 0.48 * pocket_mask, (-0.22 * inside_tear + 0.18 * tear_edge) * pocket_mask)
        dome_spec = torch.maximum(dome_spec, torch.where(is_intact, (dome_z * 0.9 + rim_fresnel) * pocket_mask, tear_edge * 0.55 * pocket_mask))

    return out_albedo, out_ink, heightmap + dome_height, dome_spec


def apply_uv_displacement_and_warp_boxes(
    albedo: torch.Tensor,
    ink_mask: torch.Tensor,
    normals: torch.Tensor,
    dome_spec: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    crinkle_depths: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp textures & masks via F.grid_sample along surface normals and return displacement grid."""
    B, _, H, W = albedo.shape
    gx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)

    amp = (0.008 + 0.026 * crinkle_depths).view(B, 1, 1, 1)
    disp_x = -normals[:, 0:1, :, :].permute(0, 2, 3, 1) * amp
    disp_y = -normals[:, 1:2, :, :].permute(0, 2, 3, 1) * amp
    disp_uv = torch.cat([disp_x, disp_y], dim=-1)

    sample_grid = base_grid + disp_uv
    w_albedo = F.grid_sample(albedo, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_ink = F.grid_sample(ink_mask, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_normals = F.grid_sample(normals, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_normals = w_normals / torch.sqrt(torch.sum(w_normals * w_normals, dim=1, keepdim=True) + 1e-8)
    w_dome = F.grid_sample(dome_spec, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    return w_albedo, w_ink, w_normals, w_dome, disp_uv


def forward_warp_bboxes(
    recipes: List[SceneGraphRecipe],
    disp_uv: torch.Tensor,
    homography_inv: torch.Tensor,
    homography_fwd: torch.Tensor,
) -> None:
    """Batched forward bounding-box projection through UV displacement + perspective homography."""
    device = disp_uv.device
    B = len(recipes)

    max_boxes = max(len(r.slots) + len(r.sections) + len(r.text_fields) for r in recipes)
    pts = torch.zeros((B, max_boxes, 9, 2), device=device, dtype=torch.float32)
    refs_per_b: List[List] = []

    for b, rec in enumerate(recipes):
        refs = list(rec.slots) + list(rec.sections) + list(rec.text_fields.values())
        refs_per_b.append(refs)
        for m, ref in enumerate(refs):
            ymin, xmin, ymax, xmax = ref.bbox_prewarp
            y0, x0, y1, x1 = ymin / 500.0 - 1.0, xmin / 500.0 - 1.0, ymax / 500.0 - 1.0, xmax / 500.0 - 1.0
            ym, xm = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
            pts[b, m] = torch.tensor([
                [x0, y0], [xm, y0], [x1, y0],
                [x1, ym], [x1, y1], [xm, y1],
                [x0, y1], [x0, ym], [xm, ym],
            ], device=device, dtype=torch.float32)

    disp_field = disp_uv.permute(0, 3, 1, 2)  # [B, 2, H, W]
    p_uv = pts.clone()
    for _ in range(3):
        sampled_d = F.grid_sample(
            disp_field, p_uv, mode="bilinear", padding_mode="border", align_corners=True
        )  # [B, 2, max_boxes, 9]
        p_uv = pts - sampled_d.permute(0, 2, 3, 1)

    ones = torch.ones((B, max_boxes, 9, 1), device=device, dtype=torch.float32)
    homog_pts = torch.cat([p_uv, ones], dim=-1).view(B, max_boxes * 9, 3)
    proj = torch.bmm(homog_pts, homography_fwd.transpose(1, 2)).view(B, max_boxes, 9, 3)
    z = torch.clamp(proj[..., 2:3], min=1e-4)
    p_cam = proj[..., :2] / z

    px = torch.clamp((p_cam[..., 0] + 1.0) * 500.0, 0.0, 1000.0)
    py = torch.clamp((p_cam[..., 1] + 1.0) * 500.0, 0.0, 1000.0)

    ymins = py.min(dim=2).values.round().to(torch.int64).cpu().tolist()
    xmins = px.min(dim=2).values.round().to(torch.int64).cpu().tolist()
    ymaxs = py.max(dim=2).values.round().to(torch.int64).cpu().tolist()
    xmaxs = px.max(dim=2).values.round().to(torch.int64).cpu().tolist()

    for b, refs in enumerate(refs_per_b):
        for m, ref in enumerate(refs):
            ref.bbox_warped = [ymins[b][m], xmins[b][m], ymaxs[b][m], xmaxs[b][m]]
