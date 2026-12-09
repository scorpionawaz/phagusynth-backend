"""3D Blister Dome, Realistic Torn-Foil Cavities & UV Displacement Pass.

Uses a single fused CUDA C++ kernel via CuPy RawKernel (zero-copy DLPack with PyTorch)
for high-throughput pocket/pill/PVC-dome/dented-silver-flap compositing in VRAM,
with a matching pure-PyTorch tensor implementation alongside it.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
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

__device__ __forceinline__ float hash2_b(float x, float y, float s) {
    float n = sinf(x * 127.1f + y * 311.7f + s * 74.7f) * 43758.5453123f;
    return n - floorf(n);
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
    float pocket_atten = 0.0f;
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
        if (fabsf(dy) > 1.75f) continue;
        float dx = (u - cx) / rx;
        if (fabsf(dx) > 1.75f) continue;

        float r2 = dx * dx + dy * dy;
        float r = sqrtf(r2 + 1e-6f);
        if (st == 0 && r > 1.02f) continue;
        if (r > 1.75f) continue;

        float pocket_mask = 1.0f - smoothstep_d(0.90f, 1.03f, r);
        float skirt_ring = expf(-((r - 0.99f) * (r - 0.99f)) / 0.0055f);

        if (st == 0) {
            // Intact 3D sculpted capsule/tablet mountain + translucent thermoformed dome
            float r_pill;
            if (ptype == 0) {
                float dx_cap = fmaxf(fabsf(dx) - 0.30f, 0.0f);
                r_pill = sqrtf(dx_cap * dx_cap + dy * dy + 1e-6f) / 0.40f;
            } else if (ptype == 1) {
                r_pill = r / 0.70f;
            } else {
                float ex = dx / 0.80f;
                float ey = dy / 0.58f;
                r_pill = sqrtf(ex * ex + ey * ey + 1e-6f);
            }

            float pill_alpha = 1.0f - smoothstep_d(0.90f, 1.0f, r_pill);
            float pr = c1_r, pg = c1_g, pb = c1_b;
            if (ptype == 0) {
                if (dx >= 0.0f) { pr = c2_r; pg = c2_g; pb = c2_b; }
                float seam = expf(-((dx - 0.02f) * (dx - 0.02f)) / 0.0014f) * 0.20f;
                pr -= seam; pg -= seam; pb -= seam;
            } else if (ptype == 2) {
                if (fabsf(dy) < 0.42f) {
                    float groove = expf(-(dx * dx) / 0.0015f) * 0.26f;
                    pr -= groove; pg -= groove; pb -= groove;
                }
            }

            float dome_z = sqrtf(fmaxf(1.0f - r2, 0.0f));
            float dome_mount = powf(fmaxf(1.0f - r2 * 0.92f, 0.0f), 0.65f);
            float pill_mount = fmaxf(1.0f - r_pill * r_pill, 0.0f);
            float pill_nz = sqrtf(fmaxf(1.0f - (r_pill * 0.82f) * (r_pill * 0.82f), 0.08f));
            float pill_shade = 0.66f + 0.34f * pill_nz - 0.06f * dy - 0.05f * dx;
            float pill_hi = expf(-((dx + 0.22f) * (dx + 0.22f) + (dy + 0.25f) * (dy + 0.25f)) / 0.050f) * sheen * 0.45f;

            pr = fminf(fmaxf(pr * pill_shade + pill_hi, 0.0f), 1.0f);
            pg = fminf(fmaxf(pg * pill_shade + pill_hi, 0.0f), 1.0f);
            pb = fminf(fmaxf(pb * pill_shade + pill_hi, 0.0f), 1.0f);

            // Translucent metallic thermoformed collar around pill instead of flat dark sticker border
            float well_lum = 0.42f + 0.32f * dome_z + 0.10f * fminf(fmaxf(1.0f - r, 0.0f), 1.0f);
            float rim_fres = expf(-((r - 0.90f) * (r - 0.90f)) / 0.0045f) * 0.44f;
            float ir = well_lum * 0.95f * (1.0f - pill_alpha) + pr * pill_alpha;
            float ig = well_lum * 0.98f * (1.0f - pill_alpha) + pg * pill_alpha;
            float ib = fminf(well_lum * 1.02f, 1.0f) * (1.0f - pill_alpha) + pb * pill_alpha;

            float sr = fminf(fmaxf(ir * 0.92f + 0.08f * dome_z + rim_fres, 0.0f), 1.0f);
            float sg = fminf(fmaxf(ig * 0.92f + 0.08f * dome_z + rim_fres, 0.0f), 1.0f);
            float sb = fminf(fmaxf(ib * 0.92f + 0.08f * dome_z + rim_fres, 0.0f), 1.0f);

            out_r = out_r * (1.0f - pocket_mask) + sr * pocket_mask;
            out_g = out_g * (1.0f - pocket_mask) + sg * pocket_mask;
            out_b = out_b * (1.0f - pocket_mask) + sb * pocket_mask;
            out_i = out_i * (1.0f - pocket_mask) + 0.16f * pocket_mask;
            // Steep sculpted 3D mountain height for capsules/domes + subtle skirt trench
            add_h += (0.76f * dome_mount + 0.32f * pill_mount * pill_alpha) * pocket_mask - 0.07f * skirt_ring;
            pocket_atten = fmaxf(pocket_atten, pocket_mask * 0.90f);
            float slot_ds = (dome_mount * (0.68f - 0.28f * pill_alpha) + rim_fres) * pocket_mask;
            if (slot_ds > max_ds) max_ds = slot_ds;
        } else {
            // 3D Volcano-crater silver blister well + multi-petal torn aluminum foil flaps
            float flap_ang = 0.45f + (float)s * 2.27f + (float)b * 0.61f;
            float c_fl = cosf(flap_ang);
            float s_fl = sinf(flap_ang);
            float fx = dx * c_fl + dy * s_fl;
            float fy = -dx * s_fl + dy * c_fl;

            float rim_swell = expf(-((r - 0.91f) * (r - 0.91f)) / 0.0080f) * 0.36f;
            float rim_shadow = expf(-((r - 0.87f) * (r - 0.87f)) / 0.0040f) * 0.32f;
            float crush_fold1 = expf(-fabsf(fx + fy * 0.65f - 0.10f) * 14.0f) * 0.22f;
            float crush_fold2 = expf(-fabsf(fx * 0.58f - fy - 0.06f) * 16.0f) * 0.16f;
            float push_crease = sinf(fx * 6.8f + fy * 4.1f + (float)s) * 0.11f - crush_fold1 * 0.55f + crush_fold2 * 0.50f;
            float dome_bowl = sqrtf(fmaxf(1.0f - r2 * 0.90f, 0.02f));
            float silver_well = 0.50f + 0.26f * dome_bowl + 0.14f * (fx * 0.5f - fy * 0.4f) + push_crease - rim_shadow + 0.16f * rim_swell;
            silver_well = fminf(fmaxf(silver_well, 0.16f), 0.92f);

            float arc_dist = fabsf(r - 0.54f) + fmaxf(0.0f, 0.10f - fx) * 1.4f;
            float crevice = expf(-(arc_dist * arc_dist) / 0.0060f) * 0.68f;
            float well_val = silver_well * (1.0f - crevice) + 0.18f * crevice;

            float sr = well_val * 0.96f;
            float sg = well_val * 0.98f;
            float sb = fminf(well_val * 1.03f, 1.0f);
            float bowl_h = (-0.46f * dome_bowl + 0.12f * crush_fold1 - 0.08f * crush_fold2 + 0.04f * push_crease) * pocket_mask + rim_swell;

            if (st == 2) {
                float frag1 = 1.0f - smoothstep_d(0.24f, 0.31f, fabsf(dx + 0.18f) * 0.85f + fabsf(dy + 0.10f) * 1.15f);
                float frag2 = 1.0f - smoothstep_d(0.19f, 0.26f, fabsf(dx - 0.20f) * 1.10f + fabsf(dy - 0.14f) * 0.90f);
                float dust_n = hash2_b(floorf((dx + 1.0f) * 26.0f), floorf((dy + 1.0f) * 26.0f), (float)s + 7.0f);
                float dust = (dust_n > 0.78f ? 1.0f : 0.0f) * (1.0f - smoothstep_d(0.45f, 0.72f, r)) * 0.72f;
                float shard_m = fminf(fmaxf(frag1 + frag2, dust), 1.0f) * pocket_mask;

                float shard_shade = 0.78f + 0.20f * (0.5f - dx * 0.3f - dy * 0.3f);
                sr = sr * (1.0f - shard_m) + fminf(c1_r * shard_shade + 0.14f * dust, 1.0f) * shard_m;
                sg = sg * (1.0f - shard_m) + fminf(c1_g * shard_shade + 0.14f * dust, 1.0f) * shard_m;
                sb = sb * (1.0f - shard_m) + fminf(c1_b * shard_shade + 0.14f * dust, 1.0f) * shard_m;
                bowl_h += 0.26f * shard_m;
            }

            out_r = out_r * (1.0f - pocket_mask) + sr * pocket_mask;
            out_g = out_g * (1.0f - pocket_mask) + sg * pocket_mask;
            out_b = out_b * (1.0f - pocket_mask) + sb * pocket_mask;
            out_i = out_i * (1.0f - pocket_mask) + 0.12f * pocket_mask;
            add_h += bowl_h;
            pocket_atten = fmaxf(pocket_atten, pocket_mask * 0.65f);

            // Tall 3D torn primary aluminum petal sticking UP above the burst rim
            float flap_scale = (st == 1) ? 1.0f : 0.74f;
            float fx_h = 0.28f;
            float flap_reach = 0.28f + (0.84f + 0.12f * sinf((float)s * 3.1f)) * flap_scale;
            float t_fl = fminf(fmaxf((fx - fx_h) / fmaxf(flap_reach - fx_h, 0.1f), 0.0f), 1.0f);
            float arch_taper = sqrtf(fmaxf(1.0f - t_fl * t_fl * 0.78f, 0.02f));
            float skew_fy = fy - 0.12f * sinf((float)s * 1.9f) * t_fl;
            float rough_edge = 0.055f * sinf(fy * 12.0f + (float)s * 2.1f) * (1.0f - 0.35f * t_fl);
            float half_w = 0.54f * arch_taper * flap_scale + rough_edge;

            float flap_long = smoothstep_d(fx_h - 0.04f, fx_h + 0.05f, fx)
                * (1.0f - smoothstep_d(flap_reach - 0.10f, flap_reach + 0.02f, fx));
            float flap_lat = 1.0f - smoothstep_d(half_w - 0.05f, half_w + 0.025f, fabsf(skew_fy));
            float flap_mask = flap_long * flap_lat;

            // Secondary opposite jagged petal erupting from the other rim edge
            float c_fl2 = cosf(flap_ang + 2.35f);
            float s_fl2 = sinf(flap_ang + 2.35f);
            float fx2 = dx * c_fl2 + dy * s_fl2;
            float fy2 = -dx * s_fl2 + dy * c_fl2;
            float f2_h = 0.44f;
            float f2_reach = 0.44f + 0.58f * flap_scale;
            float t_fl2 = fminf(fmaxf((fx2 - f2_h) / fmaxf(f2_reach - f2_h, 0.1f), 0.0f), 1.0f);
            float hw2 = 0.38f * sqrtf(fmaxf(1.0f - t_fl2 * t_fl2 * 0.80f, 0.02f)) * flap_scale + 0.035f * sinf(fy2 * 13.0f);
            float flap2_mask = smoothstep_d(f2_h - 0.03f, f2_h + 0.04f, fx2)
                * (1.0f - smoothstep_d(f2_reach - 0.08f, f2_reach + 0.02f, fx2))
                * (1.0f - smoothstep_d(hw2 - 0.04f, hw2 + 0.02f, fabsf(fy2)));
            float comb_flap = fmaxf(flap_mask, flap2_mask * 0.95f);

            // Contact shadow right under the base of torn aluminum petals
            float s_fx = fx - 0.06f;
            float s_fy = skew_fy - 0.07f;
            float s_t = fminf(fmaxf((s_fx - fx_h) / fmaxf(flap_reach - fx_h, 0.1f), 0.0f), 1.0f);
            float s_hw = 0.54f * sqrtf(fmaxf(1.0f - s_t * s_t * 0.78f, 0.02f)) * flap_scale + rough_edge;
            float s_long = smoothstep_d(fx_h - 0.01f, fx_h + 0.07f, s_fx)
                * (1.0f - smoothstep_d(flap_reach - 0.05f, flap_reach + 0.08f, s_fx));
            float s_lat = 1.0f - smoothstep_d(s_hw - 0.04f, s_hw + 0.08f, fabsf(s_fy));
            float flap_shadow = s_long * s_lat * (1.0f - comb_flap) * 0.52f;

            out_r *= (1.0f - flap_shadow);
            out_g *= (1.0f - flap_shadow);
            out_b *= (1.0f - flap_shadow);

            float arch_hi = sinf(t_fl * 2.55f) * 0.24f + sinf(t_fl2 * 2.8f) * 0.16f * flap2_mask;
            float flap_lum = fminf(fmaxf(0.70f + arch_hi + 0.10f * (skew_fy / 0.54f), 0.46f), 0.96f);
            float edge_rim = expf(-((fabsf(skew_fy) - half_w) * (fabsf(skew_fy) - half_w)) / 0.002f) * 0.14f;

            float fr = fminf(flap_lum * 0.96f + edge_rim, 1.0f);
            float fg = fminf(flap_lum * 0.98f + edge_rim, 1.0f);
            float fb = fminf(flap_lum * 1.02f + edge_rim, 1.0f);

            out_r = out_r * (1.0f - comb_flap) + fr * comb_flap;
            out_g = out_g * (1.0f - comb_flap) + fg * comb_flap;
            out_b = out_b * (1.0f - comb_flap) + fb * comb_flap;
            out_i = out_i * (1.0f - comb_flap) + 0.05f * comb_flap;

            // High peaked 3D flap geometry rising vertically off the crater rim (0.95..1.18 peak)
            float flap_h1 = (0.98f * sinf(t_fl * 2.45f) + 0.22f) * flap_mask;
            float flap_h2 = (0.64f * sinf(t_fl2 * 2.65f) + 0.14f) * flap2_mask * (1.0f - flap_mask);
            add_h += flap_h1 + flap_h2;

            float flap_ds = (0.42f * pocket_mask + 0.72f * comb_flap);
            if (flap_ds > max_ds) max_ds = flap_ds;
        }
    }

    albedo[b * 3 * hw + 0 * hw + rem] = out_r;
    albedo[b * 3 * hw + 1 * hw + rem] = out_g;
    albedo[b * 3 * hw + 2 * hw + rem] = out_b;
    ink_mask[b * hw + rem] = out_i;
    heightmap[b * hw + rem] = heightmap[b * hw + rem] * (1.0f - pocket_atten) + add_h;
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
    """Composite 3D pills, PVC domes, and dented/curled torn foil onto albedo & heightmap."""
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

    # Pure PyTorch fallback matching the CUDA kernel (for CPU / Cloud Run execution)
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    out_albedo = albedo.clone()
    out_ink = ink_mask.clone()
    comb_height = heightmap.clone()
    dome_spec = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    col1_v = col1_t.view(B, 3, 1, 1)
    col2_v = col2_t.view(B, 3, 1, 1)
    sheen_v = sheen_t.view(B, 1, 1, 1)
    b_idx = torch.arange(B, device=device, dtype=torch.float32).view(B, 1, 1, 1)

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
        pocket_mask = (1.0 - _smoothstep(0.90, 1.03, r)) * valid.float()
        skirt_ring = torch.exp(-((r - 0.99) ** 2) / 0.0055) * valid.float()

        st = state_t[:, s_idx].view(B, 1, 1, 1)
        is_intact = valid & (st == 0)
        is_torn = valid & (st > 0)
        is_crushed = valid & (st == 2)

        dome_z = torch.sqrt(torch.clamp(1.0 - r2, min=0.0))
        dome_mount = torch.pow(torch.clamp(1.0 - r2 * 0.92, min=0.0), 0.65)
        well_lum = 0.42 + 0.32 * dome_z + 0.10 * (1.0 - r).clamp(0.0, 1.0)
        well_bg = torch.cat([well_lum * 0.95, well_lum * 0.98, torch.clamp(well_lum * 1.02, max=1.0)], dim=1)

        dx_cap = torch.clamp(torch.abs(dx) - 0.30, min=0.0)
        r_cap = torch.sqrt(dx_cap * dx_cap + dy * dy + 1e-6) / 0.40
        r_pill = torch.where(
            is_capsule,
            r_cap,
            torch.where(is_round, r / 0.70, torch.sqrt((dx / 0.80) ** 2 + (dy / 0.58) ** 2 + 1e-6)),
        )
        pill_alpha = 1.0 - _smoothstep(0.90, 1.0, r_pill)
        cap_half = (dx >= 0.0).float()
        pill_col = torch.where(is_capsule, col1_v * (1.0 - cap_half) + col2_v * cap_half, col1_v)
        pill_mount = torch.clamp(1.0 - r_pill * r_pill, min=0.0)
        pill_nz = torch.sqrt(torch.clamp(1.0 - (r_pill * 0.82) ** 2, min=0.08))
        shaded_pill = torch.clamp(
            pill_col * (0.66 + 0.34 * pill_nz - 0.06 * dy - 0.05 * dx)
            + torch.exp(-((dx + 0.22) ** 2 + (dy + 0.25) ** 2) / 0.050) * sheen_v * 0.45,
            0.0,
            1.0,
        )
        rim_fresnel = torch.exp(-((r - 0.90) ** 2) / 0.0045) * 0.44
        intact_rgb = torch.clamp(
            (well_bg * (1.0 - pill_alpha) + shaded_pill * pill_alpha) * 0.92
            + 0.08 * dome_z
            + rim_fresnel,
            0.0,
            1.0,
        )

        # 3D volcano crater silver blister well + multi-petal torn aluminum flaps
        flap_ang = 0.45 + s_idx * 2.27 + b_idx * 0.61
        c_fl = torch.cos(flap_ang)
        s_fl = torch.sin(flap_ang)
        fx = dx * c_fl + dy * s_fl
        fy = -dx * s_fl + dy * c_fl

        rim_swell = torch.exp(-((r - 0.91) ** 2) / 0.0080) * 0.36
        rim_shadow = torch.exp(-((r - 0.87) ** 2) / 0.0040) * 0.32
        crush_fold1 = torch.exp(-torch.abs(fx + fy * 0.65 - 0.10) * 14.0) * 0.22
        crush_fold2 = torch.exp(-torch.abs(fx * 0.58 - fy - 0.06) * 16.0) * 0.16
        push_crease = torch.sin(fx * 6.8 + fy * 4.1 + s_idx) * 0.11 - crush_fold1 * 0.55 + crush_fold2 * 0.50
        dome_bowl = torch.sqrt(torch.clamp(1.0 - r2 * 0.90, min=0.02))
        silver_well = torch.clamp(
            0.50 + 0.26 * dome_bowl + 0.14 * (fx * 0.5 - fy * 0.4) + push_crease - rim_shadow + 0.16 * rim_swell,
            0.16,
            0.92,
        )
        arc_dist = torch.abs(r - 0.54) + torch.clamp(0.10 - fx, min=0.0) * 1.4
        crevice = torch.exp(-(arc_dist ** 2) / 0.0060) * 0.68
        well_val = silver_well * (1.0 - crevice) + 0.18 * crevice

        bowl_tint = torch.cat([well_val * 0.96, well_val * 0.98, torch.clamp(well_val * 1.03, max=1.0)], dim=1)

        frag1 = 1.0 - _smoothstep(0.24, 0.31, torch.abs(dx + 0.18) * 0.85 + torch.abs(dy + 0.10) * 1.15)
        frag2 = 1.0 - _smoothstep(0.19, 0.26, torch.abs(dx - 0.20) * 1.10 + torch.abs(dy - 0.14) * 0.90)
        dust_raw = torch.sin(torch.floor((dx + 1.0) * 26.0) * 127.1 + torch.floor((dy + 1.0) * 26.0) * 311.7 + (s_idx + 7.0) * 74.7) * 43758.5453123
        dust_n = dust_raw - torch.floor(dust_raw)
        dust = (dust_n > 0.78).float() * (1.0 - _smoothstep(0.45, 0.72, r)) * 0.72
        shard_m = torch.clamp(torch.maximum(frag1 + frag2, dust), 0.0, 1.0) * is_crushed.float()
        shard_shade = 0.78 + 0.20 * (0.5 - dx * 0.3 - dy * 0.3)
        crushed_rgb = torch.clamp(col1_v * shard_shade + 0.14 * dust, 0.0, 1.0)
        bowl_rgb = bowl_tint * (1.0 - shard_m) + crushed_rgb * shard_m

        pocket_rgb = torch.where(is_intact, intact_rgb, bowl_rgb)
        out_albedo = out_albedo * (1.0 - pocket_mask) + pocket_rgb * pocket_mask
        out_ink = out_ink * (1.0 - pocket_mask) + pocket_mask * torch.where(is_intact, 0.16, 0.12)

        intact_h = (0.76 * dome_mount + 0.32 * pill_mount * pill_alpha) * pocket_mask - 0.07 * skirt_ring
        bowl_h = (-0.46 * dome_bowl + 0.12 * crush_fold1 - 0.08 * crush_fold2 + 0.04 * push_crease + 0.26 * shard_m) * pocket_mask + rim_swell * valid.float()
        slot_h = torch.where(is_intact, intact_h, bowl_h)
        atten_k = torch.where(is_intact, 0.90, 0.65)
        comb_height = comb_height * (1.0 - pocket_mask * atten_k) + slot_h

        flap_scale = torch.where(is_crushed, 0.74, 1.0)
        fx_h = 0.28
        flap_reach = 0.28 + (0.84 + 0.12 * torch.sin(torch.tensor(s_idx * 3.1, device=device))) * flap_scale
        t_fl = torch.clamp((fx - fx_h) / torch.clamp(flap_reach - fx_h, min=0.1), 0.0, 1.0)
        arch_taper = torch.sqrt(torch.clamp(1.0 - (t_fl ** 2) * 0.78, min=0.02))
        skew_fy = fy - 0.12 * torch.sin(torch.tensor(s_idx * 1.9, device=device)) * t_fl
        rough_edge = 0.055 * torch.sin(fy * 12.0 + s_idx * 2.1) * (1.0 - 0.35 * t_fl)
        half_w = 0.54 * arch_taper * flap_scale + rough_edge

        flap_long = _smoothstep(fx_h - 0.04, fx_h + 0.05, fx) * (1.0 - _smoothstep(flap_reach - 0.10, flap_reach + 0.02, fx))
        flap_lat = 1.0 - _smoothstep(half_w - 0.05, half_w + 0.025, torch.abs(skew_fy))
        flap_mask = flap_long * flap_lat * is_torn.float()

        c_fl2 = torch.cos(flap_ang + 2.35)
        s_fl2 = torch.sin(flap_ang + 2.35)
        fx2 = dx * c_fl2 + dy * s_fl2
        fy2 = -dx * s_fl2 + dy * c_fl2
        f2_h = 0.44
        f2_reach = 0.44 + 0.58 * flap_scale
        t_fl2 = torch.clamp((fx2 - f2_h) / torch.clamp(f2_reach - f2_h, min=0.1), 0.0, 1.0)
        hw2 = 0.38 * torch.sqrt(torch.clamp(1.0 - (t_fl2 ** 2) * 0.80, min=0.02)) * flap_scale + 0.035 * torch.sin(fy2 * 13.0)
        flap2_mask = (
            _smoothstep(f2_h - 0.03, f2_h + 0.04, fx2)
            * (1.0 - _smoothstep(f2_reach - 0.08, f2_reach + 0.02, fx2))
            * (1.0 - _smoothstep(hw2 - 0.04, hw2 + 0.02, torch.abs(fy2)))
            * is_torn.float()
        )
        comb_flap = torch.maximum(flap_mask, flap2_mask * 0.95)

        s_fx = fx - 0.06
        s_fy = skew_fy - 0.07
        s_t = torch.clamp((s_fx - fx_h) / torch.clamp(flap_reach - fx_h, min=0.1), 0.0, 1.0)
        s_hw = 0.54 * torch.sqrt(torch.clamp(1.0 - (s_t ** 2) * 0.78, min=0.02)) * flap_scale + rough_edge
        s_long = _smoothstep(fx_h - 0.01, fx_h + 0.07, s_fx) * (1.0 - _smoothstep(flap_reach - 0.05, flap_reach + 0.08, s_fx))
        s_lat = 1.0 - _smoothstep(s_hw - 0.04, s_hw + 0.08, torch.abs(s_fy))
        flap_shadow = s_long * s_lat * (1.0 - comb_flap) * 0.52 * is_torn.float()

        out_albedo = out_albedo * (1.0 - flap_shadow)

        arch_hi = torch.sin(t_fl * 2.55) * 0.24 + torch.sin(t_fl2 * 2.8) * 0.16 * flap2_mask
        flap_lum = torch.clamp(0.70 + arch_hi + 0.10 * (skew_fy / 0.54), 0.46, 0.96)
        edge_rim = torch.exp(-((torch.abs(skew_fy) - half_w) ** 2) / 0.002) * 0.14
        flap_rgb = torch.cat(
            [
                torch.clamp(flap_lum * 0.96 + edge_rim, max=1.0),
                torch.clamp(flap_lum * 0.98 + edge_rim, max=1.0),
                torch.clamp(flap_lum * 1.02 + edge_rim, max=1.0),
            ],
            dim=1,
        )

        out_albedo = out_albedo * (1.0 - comb_flap) + flap_rgb * comb_flap
        out_ink = out_ink * (1.0 - comb_flap) + 0.05 * comb_flap
        flap_h1 = (0.98 * torch.sin(torch.clamp(t_fl, 0.0, 1.0) * 2.45) + 0.22) * flap_mask
        flap_h2 = (0.64 * torch.sin(torch.clamp(t_fl2, 0.0, 1.0) * 2.65) + 0.14) * flap2_mask * (1.0 - flap_mask)
        comb_height = comb_height + flap_h1 + flap_h2

        slot_ds = torch.where(
            is_intact,
            (dome_mount * (0.68 - 0.28 * pill_alpha) + rim_fresnel) * pocket_mask,
            (0.42 * pocket_mask + 0.72 * comb_flap) * is_torn.float(),
        )
        dome_spec = torch.maximum(dome_spec, slot_ds)

    return out_albedo, out_ink, comb_height, dome_spec


def apply_uv_displacement_and_warp_boxes(
    albedo: torch.Tensor,
    ink_mask: torch.Tensor,
    normals: torch.Tensor,
    dome_spec: torch.Tensor,
    recipes: List[SceneGraphRecipe],
    crinkle_depths: torch.Tensor,
    device: torch.device,
    strip_alpha: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Warp textures, masks & strip silhouette via F.grid_sample along planar fold normals."""
    B, _, H, W = albedo.shape
    gx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)

    # Calibrated fold UV shift + subtle perimeter curl so strip border bends naturally without distorting text
    amp = (0.0018 + 0.0075 * crinkle_depths).view(B, 1, 1, 1)
    disp_x = -normals[:, 0:1, :, :].permute(0, 2, 3, 1) * amp
    disp_y = -normals[:, 1:2, :, :].permute(0, 2, 3, 1) * amp

    # Add gentle radial perimeter inward pinch along steep bent corners/edges
    edge_r = torch.sqrt(grid_x * grid_x + grid_y * grid_y + 1e-6).unsqueeze(0).unsqueeze(-1)
    rim_weight = torch.clamp((edge_r - 0.65) / 0.45, 0.0, 1.0) ** 2
    rim_scale = (0.004 + 0.014 * crinkle_depths).view(B, 1, 1, 1)
    disp_x = disp_x + grid_x.view(1, H, W, 1) * rim_weight * rim_scale * 0.55
    disp_y = disp_y + grid_y.view(1, H, W, 1) * rim_weight * rim_scale * 0.55

    disp_uv = torch.cat([disp_x, disp_y], dim=-1)

    sample_grid = base_grid + disp_uv
    w_albedo = F.grid_sample(albedo, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_ink = F.grid_sample(ink_mask, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_normals = F.grid_sample(normals, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_normals = w_normals / torch.sqrt(torch.sum(w_normals * w_normals, dim=1, keepdim=True) + 1e-8)
    w_dome = F.grid_sample(dome_spec, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    w_alpha = (
        F.grid_sample(strip_alpha, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        if strip_alpha is not None
        else None
    )
    return w_albedo, w_ink, w_normals, w_dome, disp_uv, w_alpha


def warp_scalar_map(
    scalar_map: torch.Tensor,
    disp_uv: torch.Tensor,
    padding_mode: str = "zeros",
) -> torch.Tensor:
    """Warp an auxiliary [B, C, H, W] scalar map (e.g., combined height) through disp_uv."""
    B, _, H, W = scalar_map.shape
    device = scalar_map.device
    gx = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    gy = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)
    return F.grid_sample(scalar_map, base_grid + disp_uv, mode="bilinear", padding_mode=padding_mode, align_corners=True)


def forward_warp_bboxes(
    recipes: List[SceneGraphRecipe],
    disp_uv: torch.Tensor,
    homography_inv: torch.Tensor,
    homography_fwd: torch.Tensor,
    homography_fwd_b: Optional[torch.Tensor] = None,
    hinge_params: Optional[torch.Tensor] = None,
    heightmap: Optional[torch.Tensor] = None,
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

    from backend.gpu_renderer.lighting_optics import (
        _project_uv_with_folds_batched,
        pack_batch_folds,
    )
    folds_t, R_batch, fit_scale_b, any_folds = pack_batch_folds(recipes, device)
    has_relief = heightmap is not None and any(r.physics.camera_tilt_deg >= 3.0 for r in recipes)
    if any_folds or has_relief:
        relief_all = (
            F.avg_pool2d(F.avg_pool2d(heightmap, kernel_size=7, stride=1, padding=3), kernel_size=7, stride=1, padding=3)
            if heightmap is not None
            else None
        )
        u_flat = p_uv[..., 0].reshape(B, max_boxes * 9)
        v_flat = p_uv[..., 1].reshape(B, max_boxes * 9)
        xs_all, ys_all, _, _ = _project_uv_with_folds_batched(u_flat, v_flat, folds_t, R_batch, fit_scale_b, relief_all)
        p_cam[..., 0] = xs_all.view(B, max_boxes, 9)
        p_cam[..., 1] = ys_all.view(B, max_boxes, 9)

    px = torch.clamp((p_cam[..., 0] + 1.0) * 500.0, 0.0, 1000.0)
    py = torch.clamp((p_cam[..., 1] + 1.0) * 500.0, 0.0, 1000.0)

    ymins = py.min(dim=2).values.round().to(torch.int64).cpu().tolist()
    xmins = px.min(dim=2).values.round().to(torch.int64).cpu().tolist()
    ymaxs = py.max(dim=2).values.round().to(torch.int64).cpu().tolist()
    xmaxs = px.max(dim=2).values.round().to(torch.int64).cpu().tolist()

    for b, refs in enumerate(refs_per_b):
        for m, ref in enumerate(refs):
            ref.bbox_warped = [ymins[b][m], xmins[b][m], ymaxs[b][m], xmaxs[b][m]]
