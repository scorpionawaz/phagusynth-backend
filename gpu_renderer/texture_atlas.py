"""GPU Vector Texture Atlas & Typography Compositor.

Pre-renders printable ASCII glyph sprite sheets ONCE into GPU VRAM so batched
image synthesis can render arbitrary brand names, dosages, dot-matrix expiry
stamps, barcodes, and GS1 DataMatrix codes with zero CPU drawing loops.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from backend.config import (
    FONT_BRAND_PATH,
    FONT_CLINICAL_PATH,
    FONT_DOTMATRIX_PATH,
    FONT_MONO_PATH,
)
from backend.engine.recipe import SceneGraphRecipe

ASCII_START = 32
ASCII_END = 126
NUM_GLYPHS = ASCII_END - ASCII_START + 1


def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        path,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for candidate in candidates:
        try:
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size)
        except Exception:
            pass
    for fallback_name in ("arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(fallback_name, size)
        except Exception:
            pass
    return ImageFont.load_default()


class GPUGlyphAtlas:
    """Stores pre-rasterized font sprite atlases directly in VRAM."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.atlases: Dict[str, torch.Tensor] = {}
        self.glyph_dims: Dict[str, Tuple[int, int]] = {}
        self._build_atlas("brand", FONT_BRAND_PATH, size=44, cell_h=52, cell_w=34, dot_matrix=False)
        self._build_atlas("clinical", FONT_CLINICAL_PATH, size=26, cell_h=34, cell_w=20, dot_matrix=False)
        self._build_atlas("dotmatrix", FONT_DOTMATRIX_PATH, size=30, cell_h=36, cell_w=22, dot_matrix=True)
        self._build_atlas("mono", FONT_MONO_PATH, size=24, cell_h=32, cell_w=18, dot_matrix=False)

    def _build_atlas(
        self,
        name: str,
        font_path: Path,
        size: int,
        cell_h: int,
        cell_w: int,
        dot_matrix: bool,
    ) -> None:
        font = _load_font(font_path, size)
        sprites = np.zeros((NUM_GLYPHS, cell_h, cell_w), dtype=np.float32)

        for idx in range(NUM_GLYPHS):
            ch = chr(ASCII_START + idx)
            img = Image.new("L", (cell_w, cell_h), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            ox = max(0, (cell_w - tw) // 2 - bbox[0])
            oy = max(0, (cell_h - th) // 2 - bbox[1])
            draw.text((ox, oy), ch, fill=255, font=font)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            if dot_matrix:
                # Apply authentic industrial dot-matrix pin pattern while preserving readability
                yy, xx = np.mgrid[0:cell_h, 0:cell_w]
                pin_mask = ((yy % 3 != 2) | (xx % 3 != 2)).astype(np.float32)
                arr = np.clip(arr * (0.68 + 0.32 * pin_mask) * 1.15, 0.0, 1.0)
            sprites[idx] = arr

        self.atlases[name] = torch.from_numpy(sprites).to(self.device)
        self.glyph_dims[name] = (cell_h, cell_w)

    def render_text_tensor(
        self,
        text: str,
        font_key: str,
        target_h: int,
        target_w: int,
        rotation_deg: int = 0,
    ) -> torch.Tensor:
        """Assemble a string purely on GPU from the glyph atlas, returning [1, target_h, target_w]."""
        atlas = self.atlases[font_key]
        if not text:
            return torch.zeros((1, target_h, target_w), device=self.device, dtype=torch.float32)

        indices = [
            min(max(ord(c) - ASCII_START, 0), NUM_GLYPHS - 1) for c in text
        ]
        idx_t = torch.tensor(indices, device=self.device, dtype=torch.long)
        # [L, cell_h, cell_w] -> [1, 1, cell_h, L * cell_w]
        glyphs = atlas[idx_t]
        L, ch, cw = glyphs.shape
        strip = glyphs.permute(1, 0, 2).reshape(1, 1, ch, L * cw)

        if rotation_deg == 90:
            strip = torch.rot90(strip, k=1, dims=(2, 3))
        elif rotation_deg == 180:
            strip = torch.rot90(strip, k=2, dims=(2, 3))
        elif rotation_deg == 270:
            strip = torch.rot90(strip, k=3, dims=(2, 3))

        resized = F.interpolate(
            strip,
            size=(max(target_h, 2), max(target_w, 2)),
            mode="bilinear",
            align_corners=False,
        )
        return resized.squeeze(0).clamp(0.0, 1.0)


def _generate_barcode_patch(gtin: str, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Deterministic Code128-style 1D barcode rendered directly onto GPU tensor [1, h, w]."""
    digest = hashlib.sha256(gtin.encode()).digest()
    bits: List[int] = [1, 0, 1, 0]
    for byte in digest[:14]:
        for bit_i in range(8):
            bits.append((byte >> bit_i) & 1)
    bits.extend([1, 0, 1, 1])
    bar_1d = torch.tensor(bits, device=device, dtype=torch.float32).view(1, 1, 1, -1)
    bars = F.interpolate(bar_1d, size=(h, w), mode="nearest").squeeze(0)
    return bars


def _generate_datamatrix_patch(batch: str, size: int, device: torch.device) -> torch.Tensor:
    """Deterministic 16x16 GS1 DataMatrix 2D matrix rendered on GPU [1, size, size]."""
    digest = hashlib.sha256(batch.encode()).digest()
    mat = np.zeros((16, 16), dtype=np.float32)
    # L-shaped finder pattern + alternating timing border
    mat[:, 0] = 1.0
    mat[15, :] = 1.0
    for i in range(16):
        mat[0, i] = float(i % 2 == 0)
        mat[i, 15] = float(i % 2 == 1)
    for r in range(1, 15):
        for c in range(1, 15):
            b_idx = (r * 14 + c) % len(digest)
            bit = (digest[b_idx] >> ((r + c) % 8)) & 1
            mat[r, c] = float(bit)
    t = torch.from_numpy(mat).to(device).view(1, 1, 16, 16)
    return F.interpolate(t, size=(size, size), mode="nearest").squeeze(0)


def build_base_foil_batch(
    recipes: List[SceneGraphRecipe],
    atlas: GPUGlyphAtlas,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build base metallic foil albedo [B, 3, H, W] and ink-matte mask [B, 1, H, W] in VRAM.

    The ink-matte mask reduces specular metallic glare where dense ink is printed,
    while leaving embossed aluminum crimp areas highly specular.
    """
    B = len(recipes)
    H = recipes[0].image_height
    W = recipes[0].image_width

    # 1. Brushed aluminum metallic base
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)

    albedo = torch.full((B, 3, H, W), 0.78, device=device, dtype=torch.float32)
    ink_mask = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    # Anisotropic brushed silver streaks & tear perforations computed vectorized on GPU
    brush_y = torch.sin(v * 420.0 + u * 6.0) * 0.018 + torch.sin(v * 910.0) * 0.010
    albedo = albedo + brush_y

    # Strip zone coordinates (extended edge fill avoids dark fringe when UVs bend/fold borders)
    strip_mask = ((u >= 0.065) & (u <= 0.935) & (v >= 0.085) & (v <= 0.915)).float()
    crimp_zone = ((u >= 0.765) & (u <= 0.935) & (v >= 0.085) & (v <= 0.915)).float()

    # Slightly darker metallic foil tone inside crimp seam
    albedo = albedo - crimp_zone * 0.06

    # Header band and clinical footer accent per recipe
    y0_hdr = int(0.112 * H)
    y1_hdr = int(0.242 * H)
    x0_str = int(0.092 * W)
    x1_hdr = int(0.760 * W)

    y0_ftr = int(0.835 * H)
    y1_ftr = int(0.888 * H)

    # Batch accents in one tensor
    accents = torch.tensor(
        [rec.metadata.foil_accent_rgb for rec in recipes], device=device, dtype=torch.float32
    ).view(B, 3, 1, 1)
    albedo[:, :, y0_hdr:y1_hdr, x0_str:x1_hdr] = accents * 0.88 + 0.08
    ink_mask[:, :, y0_hdr:y1_hdr, x0_str:x1_hdr] = 0.55
    albedo[:, :, y1_hdr - 3:y1_hdr, x0_str:x1_hdr] = 0.94
    albedo[:, :, y0_ftr:y1_ftr, x0_str:x1_hdr] = accents * 0.25 + 0.62
    ink_mask[:, :, y0_ftr:y1_ftr, x0_str:x1_hdr] = 0.35

    # Vectorized dashed vertical perforation pattern mask
    dash_y = (torch.sin(v * 230.0) > 0.1).float() * ((v > 0.255) & (v < 0.825)).float()
    grid_x0 = int(0.125 * W)
    grid_x1 = int(0.750 * W)

    ink_white = torch.tensor((0.98, 0.98, 0.99), device=device).view(3, 1, 1)
    ink_dark = torch.tensor((0.06, 0.08, 0.12), device=device).view(3, 1, 1)
    ink_stamp = torch.tensor((0.03, 0.04, 0.06), device=device).view(3, 1, 1)
    ink_gen = torch.tensor((0.92, 0.96, 0.99), device=device).view(3, 1, 1)
    ink_mono = torch.tensor((0.08, 0.10, 0.14), device=device).view(3, 1, 1)

    for b, rec in enumerate(recipes):
        # Dosage pill badge highlight box
        dos_box = rec.text_fields["dosage"].bbox_prewarp
        dy0 = max(0, int(dos_box[0] / 1000.0 * H) - 4)
        dx0 = max(0, int(dos_box[1] / 1000.0 * W) - 8)
        dy1 = min(H, int(dos_box[2] / 1000.0 * H) + 4)
        dx1 = min(W, int(dos_box[3] / 1000.0 * W) + 8)
        albedo[b, :, dy0:dy1, dx0:dx1] = 0.96
        ink_mask[b, :, dy0:dy1, dx0:dx1] = 0.65

        # Perforated score lines between columns (single slice per col)
        cols = rec.topology.cols
        for c_i in range(1, cols):
            px = int(grid_x0 + c_i * (grid_x1 - grid_x0) / cols)
            albedo[b, :, :, px - 1:px + 1] *= (1.0 - 0.38 * dash_y[0])

        # Render user-defined packaging section ribbons & double-perforation section dividers
        if rec.sections:
            sec_y0 = y1_hdr + 2
            sec_y1 = int(0.282 * H)
            sec_h = max(sec_y1 - sec_y0, 8)
            acc_t = torch.tensor(rec.metadata.foil_accent_rgb, device=device, dtype=torch.float32).view(3, 1, 1)
            for s_idx, sec in enumerate(rec.sections):
                sx0 = int(round((sec.bbox_prewarp[1] / 1000.0) * W)) + 2
                sx1 = int(round((sec.bbox_prewarp[3] / 1000.0) * W)) - 2
                sw = max(sx1 - sx0, 12)
                bar_col = acc_t * (0.72 if s_idx % 2 == 0 else 0.45) + (0.14 if s_idx % 2 == 0 else 0.28)
                albedo[b, :, sec_y0:sec_y1, sx0:sx1] = bar_col
                ink_mask[b, :, sec_y0:sec_y1, sx0:sx1] = 0.55
                label_w = min(sw - 6, max(24, len(sec.name) * 10))
                lx0 = sx0 + max(3, (sw - label_w) // 2)
                smask = atlas.render_text_tensor(sec.name, "mono", max(sec_h - 4, 6), label_w)
                reg = albedo[b, :, sec_y0 + 2:sec_y0 + 2 + max(sec_h - 4, 6), lx0:lx0 + label_w]
                albedo[b, :, sec_y0 + 2:sec_y0 + 2 + max(sec_h - 4, 6), lx0:lx0 + label_w] = reg * (1.0 - smask) + ink_white * smask
                if s_idx > 0:
                    div_x = sx0 - 2
                    albedo[b, :, sec_y0:int(0.83 * H), max(0, div_x - 2):min(W, div_x + 2)] *= 0.48

        # Render 1D barcode on crisp white footer pad and 2D GS1 DataMatrix cleanly separated from dosage
        bc_h, bc_w = int(0.036 * H), int(0.15 * W)
        bc_y0, bc_x0 = int(0.843 * H), int(0.58 * W)
        albedo[b, :, bc_y0 - 2:bc_y0 + bc_h + 2, bc_x0 - 4:bc_x0 + bc_w + 4] = 0.95
        bc_patch = _generate_barcode_patch(rec.metadata.gtin, bc_h, bc_w, device)
        albedo[b, :, bc_y0:bc_y0 + bc_h, bc_x0:bc_x0 + bc_w] *= (1.0 - 0.88 * bc_patch)

        dm_sz = int(0.074 * H)
        dm_y0, dm_x0 = int(0.138 * H), int(0.692 * W)
        dm_patch = _generate_datamatrix_patch(rec.metadata.batch_number, dm_sz, device)
        albedo[b, :, dm_y0:dm_y0 + dm_sz, dm_x0:dm_x0 + dm_sz] = (
            0.95 * (1.0 - dm_patch) + 0.08 * dm_patch
        )

        # Render all text fields directly from GPU Glyph Atlas
        for fname, tf in rec.text_fields.items():
            ymin, xmin, ymax, xmax = tf.bbox_prewarp
            ty0 = max(0, int(round(ymin / 1000.0 * H)))
            tx0 = max(0, int(round(xmin / 1000.0 * W)))
            ty1 = min(H, int(round(ymax / 1000.0 * H)))
            tx1 = min(W, int(round(xmax / 1000.0 * W)))
            bh = max(ty1 - ty0, 4)
            bw = max(tx1 - tx0, 4)

            if fname == "brand":
                f_key, ink_col = "brand", ink_white
            elif fname == "dosage":
                f_key, ink_col = "brand", ink_dark
            elif fname in ("exp_date", "mfg_date", "batch_number"):
                f_key, ink_col = "dotmatrix", ink_stamp
            elif fname == "generic":
                f_key, ink_col = "clinical", ink_gen
            else:
                f_key, ink_col = "mono", ink_mono

            mask = atlas.render_text_tensor(tf.text, f_key, bh, bw, rotation_deg=tf.rotation_deg)
            region = albedo[b, :, ty0:ty0 + bh, tx0:tx0 + bw]
            albedo[b, :, ty0:ty0 + bh, tx0:tx0 + bw] = region * (1.0 - mask) + ink_col * mask
            ink_mask[b, :, ty0:ty0 + bh, tx0:tx0 + bw] = torch.maximum(
                ink_mask[b, :, ty0:ty0 + bh, tx0:tx0 + bw], mask * 0.70
            )

    # Soft outer mask (final rounded-corner & corner-fold cutout applied later in optics stage)
    albedo = albedo * strip_mask
    return albedo, ink_mask


def _smoothstep_t(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rounded_card_sdf(
    u_pts: torch.Tensor,
    v_pts: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Rounded die-cut blister card signed distance (negative inside card, positive outside)."""
    rx_c, ry_c = 0.046, 0.068
    du = torch.abs(u_pts - 0.50) - (0.412 - rx_c)
    dv = torch.abs(v_pts - 0.50) - (0.392 - ry_c)
    qx = torch.clamp(du, min=0.0) / rx_c
    qy = torch.clamp(dv, min=0.0) / ry_c
    in_box_d = torch.minimum(torch.maximum(du / rx_c, dv / ry_c), torch.tensor(0.0, device=device))
    return torch.sqrt(qx * qx + qy * qy + 1e-8) - 1.0 + in_box_d


def build_deformed_strip_silhouette(
    recipes: List[SceneGraphRecipe],
    foil_height: torch.Tensor,
    H: int,
    W: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate die-cut rounded-corner, curled folded-corner flaps & crease-warped silhouette.

    Returns:
        strip_alpha: [B, 1, H, W] smooth anti-aliased strip mask (outer cut corners clipped)
        fold_flap_mask: [B, 1, H, W] reflected bare silver folded-over corner flap mask
        fold_flap_shadow: [B, 1, H, W] contact shadow cast beneath curled corner flaps
        fold_flap_height: [B, 1, H, W] 3D arched corner-flap height offset
    """
    B = len(recipes)
    u = torch.linspace(0.0, 1.0, W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    v = torch.linspace(0.0, 1.0, H, device=device, dtype=torch.float32).view(1, 1, H, 1)
    u_2d = u[0, 0]
    v_2d = v[0, 0]

    crinkles = torch.tensor(
        [r.physics.crinkle_depth for r in recipes], device=device, dtype=torch.float32
    ).view(B, 1, 1, 1)

    edge_curve = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    corner_cuts = torch.full((B, 1, H, W), -1.0, device=device, dtype=torch.float32)
    fold_flap_mask = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    fold_flap_shadow = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    fold_flap_height = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)

    for b, rec in enumerate(recipes):
        cr = rec.physics.crinkle_depth
        s = rec.seed
        ph1 = (s % 97) * 0.13
        ph2 = ((s * 7) % 89) * 0.17

        # Broad organic foil edge bend along borders (3D corner uplift & Z-Fold hinges happen in lighting_optics)
        bow_u = (torch.sin(v * 6.5 + ph1) * 0.008 + torch.cos(v * 11.2 + ph2) * 0.004) * (0.25 + cr)
        bow_v = (torch.sin(u * 5.8 + ph2) * 0.010 + torch.cos(u * 10.4 + ph1) * 0.005) * (0.25 + cr)
        edge_curve[b] = bow_u[0] + bow_v[0]

    sdf_round = _rounded_card_sdf(u, v, device)
    height_pull = torch.abs(foil_height) * (0.14 + 0.22 * crinkles)
    combined_sdf = sdf_round + edge_curve * 12.0 + height_pull * 2.2
    combined_sdf = torch.maximum(combined_sdf, corner_cuts * 24.0)

    strip_alpha = 1.0 - _smoothstep_t(-0.045, 0.045, combined_sdf)
    return strip_alpha, fold_flap_mask, fold_flap_shadow, fold_flap_height
