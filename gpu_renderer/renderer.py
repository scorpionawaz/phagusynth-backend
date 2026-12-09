"""Main 100% GPU-Accelerated Procedural Renderer (Module 2).

Executes batched image synthesis entirely in VRAM (B x C x H x W float32 tensors)
to saturate GPU Tensor/CUDA cores at 50-150+ images/second.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch

from backend.config import DEFAULT_HEIGHT, DEFAULT_WIDTH
from backend.engine.recipe import SceneGraphRecipe
from backend.gpu_renderer.blister_compositor import (
    apply_uv_displacement_and_warp_boxes,
    composite_blisters_and_pills,
    forward_warp_bboxes,
    warp_scalar_map,
)
from backend.gpu_renderer.gl_context import GLOBAL_MODERNGL
from backend.gpu_renderer.lighting_optics import (
    apply_blinn_phong_glare,
    apply_camera_and_sensor_degradation,
    build_hinge_homographies,
    rotate_normals_for_hinge_fold,
)
from backend.gpu_renderer.noise_shaders import (
    compute_normals_from_heightmap,
    generate_heightmap_and_normals,
)
from backend.gpu_renderer.telemetry import GLOBAL_TELEMETRY
from backend.gpu_renderer.texture_atlas import (
    GPUGlyphAtlas,
    build_base_foil_batch,
    build_deformed_strip_silhouette,
)


@dataclass
class RenderBatchResult:
    recipes: List[SceneGraphRecipe]
    images_uint8: torch.Tensor          # [B, H, W, 3] CPU or GPU uint8
    glare_maps: Optional[torch.Tensor]  # [B, H, W] float32 in [0, 1]
    normal_maps: Optional[torch.Tensor] # [B, H, W, 3] uint8 RGB normal visualization
    elapsed_sec: float
    throughput_ips: float


def tensor_to_jpeg_bytes(img_hwc_uint8: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_hwc_uint8, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def tensor_to_png_b64(img_hwc_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_hwc_uint8, mode="PNG").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def tensor_to_jpeg_b64(img_hwc_uint8: np.ndarray, quality: int = 88) -> str:
    return base64.b64encode(tensor_to_jpeg_bytes(img_hwc_uint8, quality=quality)).decode("ascii")


class GPUSynthesisEngine:
    """Singleton GPU Synthesis Engine keeping glyph atlases & kernels resident in VRAM."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.atlas = GPUGlyphAtlas(self.device)
        self.gl_info = GLOBAL_MODERNGL.renderer_info
        self._warmed_up = False

    def warmup(self) -> None:
        if self._warmed_up:
            return
        from backend.engine.recipe import generate_recipe, PhysicsParams
        rec = generate_recipe(seed=42, physics=PhysicsParams(), image_width=DEFAULT_WIDTH, image_height=DEFAULT_HEIGHT)
        _ = self.render_batch([rec], return_aux=False, record_telemetry=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._warmed_up = True

    @torch.inference_mode()
    def render_batch(
        self,
        recipes: List[SceneGraphRecipe],
        return_aux: bool = False,
        record_telemetry: bool = True,
    ) -> RenderBatchResult:
        """Synthesize a batch of recipes completely in VRAM and update warped bounding boxes."""
        if not recipes:
            raise ValueError("recipes list must be non-empty")

        B = len(recipes)
        H = recipes[0].image_height
        W = recipes[0].image_width

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        seeds = torch.tensor([float(r.seed % 100000) for r in recipes], device=self.device, dtype=torch.float32)
        crinkles = torch.tensor([r.physics.crinkle_depth for r in recipes], device=self.device, dtype=torch.float32)
        bends = torch.tensor([0.08 + 0.14 * r.physics.crinkle_depth for r in recipes], device=self.device, dtype=torch.float32)

        # 1. Base Albedo & Typography Layer in VRAM
        albedo, ink_mask = build_base_foil_batch(recipes, self.atlas, self.device)

        # 2. CUDA Multi-Octave Voronoi Fold & Micro-Dot Embossing Heightmap
        foil_height, _ = generate_heightmap_and_normals(
            B, H, W, seeds, crinkles, bends, self.device, normal_scale=24.0
        )

        # Build die-cut rounded-corner, folded-corner & crease-bent strip silhouette
        strip_alpha, fold_flap_mask, fold_flap_shadow, fold_flap_height = build_deformed_strip_silhouette(
            recipes, foil_height, H, W, self.device
        )

        # 3. 3D Blister & Torn-Foil Compositing
        comp_albedo, comp_ink, combined_height, dome_spec = composite_blisters_and_pills(
            albedo, ink_mask, foil_height, recipes, self.device
        )

        # Apply cast contact shadow beneath curled folded corners, then draw crinkled bare silver flaps
        comp_albedo = comp_albedo * (1.0 - fold_flap_shadow)
        silver_back = torch.tensor([0.74, 0.78, 0.83], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        flap_tex = torch.clamp(silver_back + foil_height * 0.45, 0.52, 0.96)
        comp_albedo = comp_albedo * (1.0 - fold_flap_mask) + flap_tex * fold_flap_mask
        comp_ink = comp_ink * (1.0 - fold_flap_mask) + 0.05 * fold_flap_mask
        combined_height = combined_height * (1.0 - fold_flap_mask * 0.45) + fold_flap_height
        dome_spec = torch.maximum(dome_spec, fold_flap_mask * 0.80)

        # Recompute exact normals over combined foil + blister dome geometry
        normals = compute_normals_from_heightmap(combined_height, scale=24.0)

        # 4. UV Coordinate Displacement via F.grid_sample (warps textures AND strip border together)
        w_albedo, w_ink, w_normals, w_dome, disp_uv, w_alpha = apply_uv_displacement_and_warp_boxes(
            comp_albedo, comp_ink, normals, dome_spec, recipes, crinkles, self.device, strip_alpha=strip_alpha
        )
        w_height = warp_scalar_map(combined_height, disp_uv, padding_mode="zeros")

        # 5. Physically Based Metallic Specular Glare (Blinn-Phong) + 12-Step Heightfield Cast Shadows
        w_albedo, w_normals = rotate_normals_for_hinge_fold(w_albedo, w_normals, recipes, self.device)
        lit_rgb, glare_map = apply_blinn_phong_glare(
            w_albedo, w_ink, w_normals, w_dome, recipes, self.device, heightmap=w_height
        )

        # 6. GPU Multi-Fold & 3D Mountain Relief Homography + Sensor Degradation Pass
        H_fwd, H_inv, H_fwd_b, H_inv_b, hinge_params = build_hinge_homographies(recipes, self.device)
        final_rgb, warped_glare, cam_normals = apply_camera_and_sensor_degradation(
            lit_rgb,
            glare_map,
            w_normals,
            recipes,
            H_inv,
            self.device,
            strip_alpha=w_alpha,
            H_inv_b=H_inv_b,
            hinge_params=hinge_params,
            heightmap=w_height,
        )

        # Transform all ground-truth bounding boxes analytically through UV disp + 3D Relief + Multi-Folds
        forward_warp_bboxes(
            recipes, disp_uv, H_inv, H_fwd, homography_fwd_b=H_fwd_b, hinge_params=hinge_params, heightmap=w_height
        )

        # Measure real rendered glare intensity inside each warped target ROI using one CPU transfer
        glare_cpu = (warped_glare[:, 0] > 0.65).to(torch.float32).cpu().numpy()
        for b, rec in enumerate(recipes):
            g_b = glare_cpu[b]
            for tf in rec.text_fields.values():
                ymin, xmin, ymax, xmax = tf.bbox_warped
                y0 = max(0, min(H - 1, int(ymin / 1000.0 * H)))
                x0 = max(0, min(W - 1, int(xmin / 1000.0 * W)))
                y1 = max(y0 + 1, min(H, int(ymax / 1000.0 * H)))
                x1 = max(x0 + 1, min(W, int(xmax / 1000.0 * W)))
                washed = float(g_b[y0:y1, x0:x1].mean())
                tf.occlusion_ratio = round(max(tf.occlusion_ratio, washed), 4)

        images_u8 = (final_rgb.permute(0, 2, 3, 1) * 255.0).clamp(0.0, 255.0).to(torch.uint8)

        normal_u8 = None
        glare_out = None
        if return_aux:
            # Map perspective-aligned warped normals from [-1, 1] -> [0, 255] RGB visualization
            n_vis = ((cam_normals.permute(0, 2, 3, 1) + 1.0) * 0.5 * 255.0).clamp(0.0, 255.0).to(torch.uint8)
            normal_u8 = n_vis.cpu()
            glare_out = warped_glare[:, 0].cpu()

        images_cpu = images_u8.cpu()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        ips = GLOBAL_TELEMETRY.record_batch(B, elapsed) if record_telemetry else (B / max(elapsed, 1e-6))

        return RenderBatchResult(
            recipes=recipes,
            images_uint8=images_cpu,
            glare_maps=glare_out,
            normal_maps=normal_u8,
            elapsed_sec=elapsed,
            throughput_ips=round(ips, 2),
        )


_ENGINE: Optional[GPUSynthesisEngine] = None


def get_gpu_engine() -> GPUSynthesisEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = GPUSynthesisEngine()
        _ENGINE.warmup()
    return _ENGINE
