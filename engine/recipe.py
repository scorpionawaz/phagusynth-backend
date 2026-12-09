"""Module 1: Parametric Recipe & Scene-Graph Engine.

Generates a deterministic JSON state representing the physical and semantic truth
of a pharmaceutical blister pack / medicine strip before any pixels are drawn.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


# Curated pharmaceutical database with dosage confounders (e.g., 50 mg vs 500 mg)
PHARMA_CATALOG = [
    {
        "brand": "CARDIOVEX",
        "generic": "Atorvastatin Calcium",
        "strengths": [10, 20, 40, 80],
        "confounder_map": {10: 100, 20: 200, 40: 400, 80: 800},
        "theme": (0.06, 0.42, 0.62),  # Deep clinical teal-blue
        "pill_type": "scored_oval",
        "pill_primary": (0.96, 0.96, 0.94),
        "pill_secondary": (0.96, 0.96, 0.94),
    },
    {
        "brand": "AMOXICOR",
        "generic": "Amoxicillin Trihydrate",
        "strengths": [250, 500],
        "confounder_map": {250: 25, 500: 50},
        "theme": (0.72, 0.14, 0.18),  # Medical crimson
        "pill_type": "capsule",
        "pill_primary": (0.82, 0.12, 0.16),
        "pill_secondary": (0.95, 0.85, 0.35),
    },
    {
        "brand": "METFOREX",
        "generic": "Metformin Hydrochloride",
        "strengths": [50, 500, 850, 1000],
        "confounder_map": {50: 500, 500: 50, 850: 85, 1000: 100},
        "theme": (0.09, 0.34, 0.68),  # Cobalt blue
        "pill_type": "round_tablet",
        "pill_primary": (0.95, 0.96, 0.98),
        "pill_secondary": (0.95, 0.96, 0.98),
    },
    {
        "brand": "LOSARIL",
        "generic": "Losartan Potassium",
        "strengths": [25, 50, 100],
        "confounder_map": {25: 250, 50: 500, 100: 10},
        "theme": (0.07, 0.48, 0.36),  # Pharmacy emerald
        "pill_type": "round_tablet",
        "pill_primary": (0.88, 0.94, 0.89),
        "pill_secondary": (0.88, 0.94, 0.89),
    },
    {
        "brand": "CEFADROX",
        "generic": "Cefadroxil Monohydrate",
        "strengths": [250, 500],
        "confounder_map": {250: 25, 500: 50},
        "theme": (0.45, 0.18, 0.62),  # Royal violet
        "pill_type": "capsule",
        "pill_primary": (0.14, 0.36, 0.72),
        "pill_secondary": (0.96, 0.96, 0.96),
    },
    {
        "brand": "PANTOZOL",
        "generic": "Pantoprazole Sodium",
        "strengths": [20, 40],
        "confounder_map": {20: 200, 40: 400},
        "theme": (0.76, 0.40, 0.08),  # Clinical amber
        "pill_type": "scored_oval",
        "pill_primary": (0.96, 0.84, 0.42),
        "pill_secondary": (0.96, 0.84, 0.42),
    },
    {
        "brand": "AZITHROX",
        "generic": "Azithromycin Dihydrate",
        "strengths": [250, 500],
        "confounder_map": {250: 25, 500: 50},
        "theme": (0.12, 0.44, 0.56),  # Cyan-slate
        "pill_type": "scored_oval",
        "pill_primary": (0.94, 0.76, 0.80),
        "pill_secondary": (0.94, 0.76, 0.80),
    },
    {
        "brand": "NEUROCALM",
        "generic": "Gabapentin USP",
        "strengths": [100, 300, 400],
        "confounder_map": {100: 10, 300: 30, 400: 40},
        "theme": (0.18, 0.28, 0.48),  # Navy slate
        "pill_type": "capsule",
        "pill_primary": (0.92, 0.52, 0.12),
        "pill_secondary": (0.97, 0.95, 0.90),
    },
]

LOOKALIKE_GROUPS = [
    ("0", "O"),
    ("5", "S"),
    ("1", "7"),
    ("8", "B"),
    ("2", "Z"),
]


class CustomSectionSpec(BaseModel):
    name: str = Field("SECTION A", min_length=1, max_length=20)
    cols: int = Field(2, ge=1, le=6)
    pill_type: Optional[Literal["capsule", "round_tablet", "scored_oval"]] = None
    state_mode: Literal["mixed", "all_intact", "all_popped", "all_crushed"] = "mixed"


class PhysicsParams(BaseModel):
    glare_intensity: float = Field(0.45, ge=0.0, le=1.0)
    crinkle_depth: float = Field(0.35, ge=0.0, le=1.0)
    fold_count: int = Field(1, ge=0, le=4)
    fold_angle_deg: float = Field(34.0, ge=0.0, le=55.0)
    camera_tilt_deg: float = Field(12.0, ge=0.0, le=45.0)
    popped_ratio: float = Field(0.30, ge=0.0, le=0.9)
    crushed_ratio: float = Field(0.10, ge=0.0, le=0.5)
    sensor_noise: float = Field(0.15, ge=0.0, le=1.0)
    motion_blur: float = Field(0.10, ge=0.0, le=1.0)
    chromatic_aberration: float = Field(0.15, ge=0.0, le=1.0)
    enable_lookalike_trap: bool = True
    enable_orientation_trap: bool = True
    light_azimuth_deg: Optional[float] = None
    light_elevation_deg: Optional[float] = None
    grid_rows: Optional[int] = None
    grid_cols: Optional[int] = None
    pill_type: Optional[Literal["capsule", "round_tablet", "scored_oval"]] = None
    # User-defined custom medicine & section configuration
    custom_brand_name: Optional[str] = None
    custom_generic_name: Optional[str] = None
    custom_dosage_mg: Optional[int] = Field(None, ge=1, le=5000)
    custom_theme_rgb: Optional[Tuple[float, float, float]] = None
    custom_sections: Optional[List[CustomSectionSpec]] = None


class PharmaceuticalMetadata(BaseModel):
    brand_name: str
    generic_name: str
    dosage_mg: int
    dosage_str: str
    dosage_confounder_mg: int
    batch_number: str
    mfg_date: str  # MM/YY
    exp_date: str  # MM/YY
    manufacturer_code: str
    gtin: str
    foil_accent_rgb: Tuple[float, float, float]


class GridTopology(BaseModel):
    rows: int
    cols: int
    pill_type: Literal["capsule", "round_tablet", "scored_oval"]
    pill_color_primary: Tuple[float, float, float]
    pill_color_secondary: Tuple[float, float, float]
    pill_sheen: float


class SlotTruth(BaseModel):
    index: int
    row: int
    col: int
    state: int  # 0 = intact pill, 1 = popped/empty torn foil, 2 = half-crushed
    state_label: str
    center_norm: Tuple[float, float]  # (y_norm, x_norm) in [0, 1]
    radius_norm: Tuple[float, float]  # (ry, rx) in [0, 1]
    bbox_prewarp: List[int]  # [ymin, xmin, ymax, xmax] in [0, 1000]
    bbox_warped: List[int] = Field(default_factory=list)
    occlusion_ratio: float = 0.0
    section_index: int = 0
    section_name: str = ""
    pill_type: Optional[Literal["capsule", "round_tablet", "scored_oval"]] = None


class SectionTruth(BaseModel):
    section_index: int
    name: str
    col_start: int
    col_end: int
    rows: int
    cols: int
    pill_type: Literal["capsule", "round_tablet", "scored_oval"]
    state_mode: str = "mixed"
    intact_count: int = 0
    popped_count: int = 0
    crushed_count: int = 0
    slot_indices: List[int] = Field(default_factory=list)
    bbox_prewarp: List[int] = Field(default_factory=list)
    bbox_warped: List[int] = Field(default_factory=list)


class TextFieldTruth(BaseModel):
    field_name: str
    text: str
    rotation_deg: int = 0
    on_crimp_seam: bool = False
    bbox_prewarp: List[int]  # [ymin, xmin, ymax, xmax] in [0, 1000]
    bbox_warped: List[int] = Field(default_factory=list)
    occlusion_ratio: float = 0.0


class AdversarialTraps(BaseModel):
    lookalike_trap_active: bool
    lookalike_pairs_used: List[str]
    crimp_seam_overlap: bool
    orientation_trap_active: bool
    exp_rotation_deg: int
    dosage_confounder_str: str


class SceneGraphRecipe(BaseModel):
    recipe_id: str
    seed: int
    image_width: int
    image_height: int
    metadata: PharmaceuticalMetadata
    topology: GridTopology
    slots: List[SlotTruth]
    sections: List[SectionTruth] = Field(default_factory=list)
    text_fields: Dict[str, TextFieldTruth]
    traps: AdversarialTraps
    physics: PhysicsParams
    light_azimuth_deg: float
    light_elevation_deg: float
    camera_pitch_deg: float
    camera_yaw_deg: float
    camera_roll_deg: float
    evidence_guaranteed: bool
    max_target_occlusion: float
    degradation_bucket: str

    @property
    def intact_count(self) -> int:
        return sum(1 for s in self.slots if s.state == 0)

    @property
    def popped_count(self) -> int:
        return sum(1 for s in self.slots if s.state == 1)

    @property
    def crushed_count(self) -> int:
        return sum(1 for s in self.slots if s.state == 2)


def classify_degradation_bucket(physics: PhysicsParams) -> str:
    """Assign a canonical degradation bucket matching Module 4 specs."""
    if physics.camera_tilt_deg >= 24.0:
        return "extreme_angle"
    if physics.crinkle_depth >= 0.55 or (physics.fold_count >= 2 and physics.fold_angle_deg >= 32.0):
        return "heavy_crinkle"
    if physics.glare_intensity >= 0.55:
        return "high_glare"
    return "low_glare"


def _compute_bbox_occlusion(
    box: List[int],
    other_boxes: List[List[int]],
    hotspot_center_norm: Tuple[float, float],
    hotspot_radius_norm: float,
    glare_intensity: float,
) -> float:
    """Estimate fraction of target region covered by conflicting elements or severe glare."""
    ymin, xmin, ymax, xmax = [v / 1000.0 for v in box]
    area = max((ymax - ymin) * (xmax - xmin), 1e-6)

    # Geometric intersection with other boxes (e.g. adjacent torn foil)
    max_overlap = 0.0
    for ob in other_boxes:
        oymin, oxmin, oymax, oxmax = [v / 1000.0 for v in ob]
        iymin = max(ymin, oymin)
        ixmin = max(xmin, oxmin)
        iymax = min(ymax, oymax)
        ixmax = min(xmax, oxmax)
        if iymax > iymin and ixmax > ixmin:
            inter = (iymax - iymin) * (ixmax - ixmin)
            max_overlap = max(max_overlap, inter / area)

    # Specular hotspot overlap estimate
    hy, hx = hotspot_center_norm
    cy = 0.5 * (ymin + ymax)
    cx = 0.5 * (xmin + xmax)
    dist = ((cy - hy) ** 2 + (cx - hx) ** 2) ** 0.5
    if dist < hotspot_radius_norm and glare_intensity > 0.35:
        # Smooth falloff inside specular cone
        glare_occ = max(0.0, (1.0 - dist / hotspot_radius_norm) * 0.24 * glare_intensity)
    else:
        glare_occ = 0.0

    return min(1.0, max_overlap + glare_occ)


def _make_lookalike_batch(rng: random.Random, enable_trap: bool) -> Tuple[str, List[str]]:
    if not enable_trap:
        num = rng.randint(100000, 999999)
        return f"LOT-{num}", []

    # Inject visually confusable pairs directly into the batch code
    chosen = rng.sample(LOOKALIKE_GROUPS, k=2)
    chars: List[str] = [rng.choice(["B", "L", "K", "M"])]
    used_pairs: List[str] = []
    for a, b in chosen:
        chars.append(a)
        chars.append(b)
        used_pairs.append(f"{a}/{b}")
    chars.extend(str(rng.randint(10, 99)))
    return "".join(chars), used_pairs


def _clean_ascii_label(raw: Optional[str], fallback: str, max_len: int, upper: bool = False) -> str:
    if not raw:
        return fallback
    cleaned = re.sub(r"[^A-Za-z0-9 \-+/\.()]", "", raw).strip()[:max_len]
    if not cleaned:
        return fallback
    return cleaned.upper() if upper else cleaned


def generate_recipe(
    seed: Optional[int] = None,
    physics: Optional[PhysicsParams] = None,
    image_width: int = 768,
    image_height: int = 512,
) -> SceneGraphRecipe:
    """Create a deterministic, Evidence-Guaranteed SceneGraphRecipe."""
    if seed is None:
        seed = random.SystemRandom().randint(1, 2**31 - 1)
    rng = random.Random(seed)
    phys = physics.model_copy(deep=True) if physics is not None else PhysicsParams()

    drug = rng.choice(PHARMA_CATALOG)
    brand_name = _clean_ascii_label(phys.custom_brand_name, drug["brand"], 18, upper=True)
    generic_name = _clean_ascii_label(phys.custom_generic_name, drug["generic"], 28, upper=False)
    if phys.custom_dosage_mg is not None:
        dosage_mg = int(phys.custom_dosage_mg)
        confounder_mg = (dosage_mg // 10) if (dosage_mg >= 100 and dosage_mg % 10 == 0) else (dosage_mg * 10)
    else:
        dosage_mg = rng.choice(drug["strengths"])
        confounder_mg = drug["confounder_map"][dosage_mg]
    dosage_str = f"{dosage_mg} mg"
    theme_rgb = tuple(float(max(0.02, min(0.95, c))) for c in phys.custom_theme_rgb) if phys.custom_theme_rgb else drug["theme"]

    # Mfg & Exp dates (EXP is 24 to 48 months after MFG)
    mfg_month = rng.randint(1, 12)
    mfg_year = rng.randint(23, 25)
    exp_months_total = mfg_year * 12 + (mfg_month - 1) + rng.choice([24, 36, 48])
    exp_year = exp_months_total // 12
    exp_month = (exp_months_total % 12) + 1
    mfg_date = f"{mfg_month:02d}/{mfg_year:02d}"
    exp_date = f"{exp_month:02d}/{exp_year:02d}"

    batch_number, lookalike_pairs = _make_lookalike_batch(rng, phys.enable_lookalike_trap)
    mfg_code = f"LIC-PH-{rng.randint(104, 989)}-{rng.choice(['RX', 'USP', 'GMP'])}"
    gtin = f"0890{rng.randint(1000000000, 9999999999)}"

    metadata = PharmaceuticalMetadata(
        brand_name=brand_name,
        generic_name=generic_name,
        dosage_mg=dosage_mg,
        dosage_str=dosage_str,
        dosage_confounder_mg=confounder_mg,
        batch_number=batch_number,
        mfg_date=mfg_date,
        exp_date=exp_date,
        manufacturer_code=mfg_code,
        gtin=gtin,
        foil_accent_rgb=theme_rgb,
    )

    # Resolve grid & optional user-defined section partitioning
    base_pill_type = phys.pill_type if phys.pill_type else drug["pill_type"]
    has_custom_sections = bool(phys.custom_sections and len(phys.custom_sections) > 0)
    if has_custom_sections and phys.custom_sections is not None:
        clean_secs = phys.custom_sections[:4]
        col_list = [max(1, min(6, s.cols)) for s in clean_secs]
        while sum(col_list) > 8:
            max_i = col_list.index(max(col_list))
            col_list[max_i] -= 1
        while sum(col_list) < 2:
            col_list[0] += 1
        cols = sum(col_list)
        rows = max(1, min(4, phys.grid_rows if phys.grid_rows else 2))
    else:
        rows = max(1, min(4, phys.grid_rows)) if phys.grid_rows else rng.choice([2, 3])
        cols = max(2, min(8, phys.grid_cols)) if phys.grid_cols else (4 if rows == 3 else rng.choice([4, 5, 6]))
        col_list = [cols]

    topology = GridTopology(
        rows=rows,
        cols=cols,
        pill_type=base_pill_type,
        pill_color_primary=drug["pill_primary"],
        pill_color_secondary=drug["pill_secondary"],
        pill_sheen=round(rng.uniform(0.55, 0.92), 3),
    )

    # Strip layout in normalized [0, 1] image space:
    # Blister strip occupies roughly x: [0.09, 0.91], y: [0.11, 0.89]
    strip_left, strip_right = 0.09, 0.91
    strip_top, strip_bottom = 0.11, 0.89
    crimp_margin_right = 0.14  # Metallic crimp zone for EXP / BATCH stamps
    header_height = 0.13       # Top brand + dosage banner

    grid_left = strip_left + 0.035
    grid_right = strip_right - crimp_margin_right - 0.02
    # Reserve crisp section header band below brand banner when custom sections are active
    grid_top = strip_top + header_height + (0.048 if has_custom_sections else 0.03)
    grid_bottom = strip_bottom - 0.07

    cell_w = (grid_right - grid_left) / cols
    cell_h = (grid_bottom - grid_top) / rows

    # Build column -> section mapping
    col_to_sec: List[Tuple[int, str, str, str]] = []
    if has_custom_sections and phys.custom_sections is not None:
        clean_secs = phys.custom_sections[:4]
        for s_idx, (sec_spec, sec_cols) in enumerate(zip(clean_secs, col_list)):
            sec_label = _clean_ascii_label(sec_spec.name, f"SECTION {s_idx + 1}", 16, upper=True)
            sec_ptype = sec_spec.pill_type if sec_spec.pill_type else base_pill_type
            for _ in range(sec_cols):
                col_to_sec.append((s_idx, sec_label, sec_ptype, sec_spec.state_mode))
    else:
        for _ in range(cols):
            col_to_sec.append((0, "PRIMARY", base_pill_type, "mixed"))

    total_slots = rows * cols
    states: List[int] = []
    for idx in range(total_slots):
        c_idx = idx % cols
        _, _, _, smode = col_to_sec[c_idx]
        if smode == "all_intact":
            states.append(0)
        elif smode == "all_popped":
            states.append(1)
        elif smode == "all_crushed":
            states.append(2)
        else:
            r = rng.random()
            if r < phys.popped_ratio:
                states.append(1)
            elif r < phys.popped_ratio + phys.crushed_ratio:
                states.append(2)
            else:
                states.append(0)

    # Guarantee at least one intact pill and (when mixed states allow) at least one popped target
    all_explicit_locked = has_custom_sections and all(
        col_to_sec[c][3] != "mixed" for c in range(cols)
    )
    if not all_explicit_locked:
        if all(s != 0 for s in states):
            states[rng.randrange(total_slots)] = 0
        if phys.popped_ratio > 0.01 and all(s != 1 for s in states):
            intact_indices = [i for i, s in enumerate(states) if s == 0]
            if len(intact_indices) > 1:
                states[rng.choice(intact_indices)] = 1

    state_names = {0: "intact", 1: "popped", 2: "half_crushed"}
    slots: List[SlotTruth] = []
    for idx in range(total_slots):
        r_idx = idx // cols
        c_idx = idx % cols
        sec_idx, sec_name, sec_ptype, _ = col_to_sec[c_idx]
        cy = grid_top + (r_idx + 0.5) * cell_h
        cx = grid_left + (c_idx + 0.5) * cell_w
        ry = min(cell_h * 0.36, 0.095)
        rx = min(cell_w * 0.36, 0.068) if sec_ptype != "capsule" else min(cell_w * 0.40, 0.075)
        bbox = [
            int(round((cy - ry) * 1000)),
            int(round((cx - rx) * 1000)),
            int(round((cy + ry) * 1000)),
            int(round((cx + rx) * 1000)),
        ]
        slots.append(
            SlotTruth(
                index=idx,
                row=r_idx,
                col=c_idx,
                state=states[idx],
                state_label=state_names[states[idx]],
                center_norm=(round(cy, 5), round(cx, 5)),
                radius_norm=(round(ry, 5), round(rx, 5)),
                bbox_prewarp=bbox,
                bbox_warped=list(bbox),
                section_index=sec_idx,
                section_name=sec_name,
                pill_type=sec_ptype,
            )
        )

    sections: List[SectionTruth] = []
    if has_custom_sections and phys.custom_sections is not None:
        col_cursor = 0
        for s_idx, (sec_spec, sec_cols) in enumerate(zip(phys.custom_sections[:4], col_list)):
            c0 = col_cursor
            c1 = col_cursor + sec_cols - 1
            col_cursor += sec_cols
            sec_slots = [s for s in slots if s.section_index == s_idx]
            sx0 = int(round((grid_left + c0 * cell_w) * 1000))
            sx1 = int(round((grid_left + (c1 + 1) * cell_w) * 1000))
            sy0 = int(round((grid_top - 0.036) * 1000))
            sy1 = int(round(grid_bottom * 1000))
            sbbox = [sy0, sx0, sy1, sx1]
            sections.append(
                SectionTruth(
                    section_index=s_idx,
                    name=_clean_ascii_label(sec_spec.name, f"SECTION {s_idx + 1}", 16, upper=True),
                    col_start=c0,
                    col_end=c1,
                    rows=rows,
                    cols=sec_cols,
                    pill_type=sec_spec.pill_type if sec_spec.pill_type else base_pill_type,
                    state_mode=sec_spec.state_mode,
                    intact_count=sum(1 for s in sec_slots if s.state == 0),
                    popped_count=sum(1 for s in sec_slots if s.state == 1),
                    crushed_count=sum(1 for s in sec_slots if s.state == 2),
                    slot_indices=[s.index for s in sec_slots],
                    bbox_prewarp=sbbox,
                    bbox_warped=list(sbbox),
                )
            )

    # Orientation trap: rotate expiry stamp 90 deg or 180 deg relative to brand typography
    exp_rot = 0
    if phys.enable_orientation_trap:
        exp_rot = rng.choice([90, 180])

    crimp_x0 = int(round((strip_right - crimp_margin_right + 0.012) * 1000))
    crimp_x1 = int(round((strip_right - 0.012) * 1000))

    # Define exact text bounding boxes in normalized [0, 1000] space
    text_fields: Dict[str, TextFieldTruth] = {
        "brand": TextFieldTruth(
            field_name="brand",
            text=metadata.brand_name,
            rotation_deg=0,
            bbox_prewarp=[
                int(round((strip_top + 0.018) * 1000)),
                int(round((strip_left + 0.028) * 1000)),
                int(round((strip_top + 0.074) * 1000)),
                int(round((strip_left + 0.34) * 1000)),
            ],
        ),
        "generic": TextFieldTruth(
            field_name="generic",
            text=metadata.generic_name,
            rotation_deg=0,
            bbox_prewarp=[
                int(round((strip_top + 0.078) * 1000)),
                int(round((strip_left + 0.028) * 1000)),
                int(round((strip_top + 0.114) * 1000)),
                int(round((strip_left + 0.365) * 1000)),
            ],
        ),
        "dosage": TextFieldTruth(
            field_name="dosage",
            text=metadata.dosage_str,
            rotation_deg=0,
            bbox_prewarp=[
                int(round((strip_top + 0.022) * 1000)),
                int(round((strip_left + 0.39) * 1000)),
                int(round((strip_top + 0.102) * 1000)),
                int(round((strip_left + 0.56) * 1000)),
            ],
        ),
        "exp_date": TextFieldTruth(
            field_name="exp_date",
            text=f"EXP {metadata.exp_date}",
            rotation_deg=exp_rot,
            on_crimp_seam=True,
            bbox_prewarp=[
                int(round((strip_top + 0.125) * 1000)),
                crimp_x0 + 8,
                int(round((strip_top + 0.375) * 1000)) if exp_rot == 90 else int(round((strip_top + 0.245) * 1000)),
                crimp_x1 - 6,
            ],
        ),
        "mfg_date": TextFieldTruth(
            field_name="mfg_date",
            text=f"MFG {metadata.mfg_date}",
            rotation_deg=exp_rot,
            on_crimp_seam=True,
            bbox_prewarp=[
                int(round((strip_top + 0.405) * 1000)) if exp_rot == 90 else int(round((strip_top + 0.285) * 1000)),
                crimp_x0 + 8,
                int(round((strip_top + 0.605) * 1000)) if exp_rot == 90 else int(round((strip_top + 0.400) * 1000)),
                crimp_x1 - 6,
            ],
        ),
        "batch_number": TextFieldTruth(
            field_name="batch_number",
            text=metadata.batch_number,
            rotation_deg=90 if exp_rot == 90 else 0,
            on_crimp_seam=True,
            bbox_prewarp=[
                int(round((strip_bottom - 0.17) * 1000)),
                crimp_x0 - 12 if exp_rot == 0 else crimp_x0 + 8,
                int(round((strip_bottom - 0.02) * 1000)),
                crimp_x1 - 6,
            ],
        ),
        "manufacturer_code": TextFieldTruth(
            field_name="manufacturer_code",
            text=metadata.manufacturer_code,
            rotation_deg=0,
            bbox_prewarp=[
                int(round((strip_bottom - 0.055) * 1000)),
                int(round((strip_left + 0.03) * 1000)),
                int(round((strip_bottom - 0.015) * 1000)),
                int(round((strip_left + 0.36) * 1000)),
            ],
        ),
    }

    # Evidence Guarantee Check: resample light angles if specular cone occludes > 25% of target
    azimuth = phys.light_azimuth_deg
    elevation = phys.light_elevation_deg
    max_occ = 1.0
    chosen_az = 35.0
    chosen_el = 55.0

    for attempt in range(12):
        az = azimuth if azimuth is not None else rng.uniform(15.0, 345.0)
        el = elevation if elevation is not None else rng.uniform(32.0, 72.0)

        # Predict approximate specular lobe center on strip from light incidence
        import math
        az_rad = math.radians(az)
        el_rad = math.radians(el)
        shift = 0.22 * math.cos(el_rad)
        hy = 0.50 + shift * math.sin(az_rad)
        hx = 0.50 + shift * math.cos(az_rad)
        h_rad = 0.14 + 0.10 * phys.glare_intensity

        all_slot_boxes = [s.bbox_prewarp for s in slots]
        worst = 0.0
        for s in slots:
            others = [b for j, b in enumerate(all_slot_boxes) if j != s.index]
            occ = _compute_bbox_occlusion(s.bbox_prewarp, others, (hy, hx), h_rad, phys.glare_intensity)
            s.occlusion_ratio = round(occ, 4)
            worst = max(worst, occ)
        for tf in text_fields.values():
            occ = _compute_bbox_occlusion(tf.bbox_prewarp, all_slot_boxes, (hy, hx), h_rad, phys.glare_intensity)
            tf.occlusion_ratio = round(occ, 4)
            worst = max(worst, occ)

        chosen_az, chosen_el, max_occ = az, el, worst
        if worst <= 0.25:
            break
        # If fixed light angle was provided, break on first check after updating values
        if azimuth is not None and elevation is not None:
            break

    # Bounded camera tilt angles
    max_tilt = phys.camera_tilt_deg
    cam_pitch = rng.uniform(-max_tilt, max_tilt) * 0.75
    cam_yaw = rng.uniform(-max_tilt, max_tilt) * 0.85
    cam_roll = rng.uniform(-min(max_tilt, 18.0), min(max_tilt, 18.0)) * 0.55

    traps = AdversarialTraps(
        lookalike_trap_active=phys.enable_lookalike_trap and len(lookalike_pairs) > 0,
        lookalike_pairs_used=lookalike_pairs,
        crimp_seam_overlap=True,
        orientation_trap_active=exp_rot != 0,
        exp_rotation_deg=exp_rot,
        dosage_confounder_str=f"{confounder_mg} mg",
    )

    sec_sig = "|".join(f"{s.name}:{s.cols}:{s.pill_type}:{s.state_mode}" for s in sections)
    recipe_hash = hashlib.sha256(
        f"{seed}:{metadata.brand_name}:{dosage_mg}:{batch_number}:{sec_sig}".encode()
    ).hexdigest()[:12]

    return SceneGraphRecipe(
        recipe_id=f"pgs-{recipe_hash}",
        seed=seed,
        image_width=image_width,
        image_height=image_height,
        metadata=metadata,
        topology=topology,
        slots=slots,
        sections=sections,
        text_fields=text_fields,
        traps=traps,
        physics=phys,
        light_azimuth_deg=round(chosen_az, 2),
        light_elevation_deg=round(chosen_el, 2),
        camera_pitch_deg=round(cam_pitch, 2),
        camera_yaw_deg=round(cam_yaw, 2),
        camera_roll_deg=round(cam_roll, 2),
        evidence_guaranteed=(max_occ <= 0.25),
        max_target_occlusion=round(max_occ, 4),
        degradation_bucket=classify_degradation_bucket(phys),
    )
