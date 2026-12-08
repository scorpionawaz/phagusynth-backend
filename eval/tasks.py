"""Module 3: Automated Task Compiler & Deterministic Verifier.

Transforms each rendered image and its ground-truth SceneGraphRecipe into four
structured evaluation tasks with zero LLM involvement in answer creation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel

from backend.engine.recipe import SceneGraphRecipe

MONTH_MAP = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}

NUMBER_WORDS = {
    "zero": 0, "none": 0, "no": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}


class EvaluationTask(BaseModel):
    task_id: str
    recipe_id: str
    category: str  # glare_micro_ocr | spatial_counting | dosage_safety | spatial_grounding
    category_label: str
    question: str
    ground_truth: Any
    ground_truth_display: str
    target_bbox_warped: Optional[List[int]] = None
    all_target_bboxes: Optional[List[List[int]]] = None
    failure_taxonomy_label: str
    degradation_bucket: str


class VerificationResult(BaseModel):
    passed: bool
    normalized_prediction: str
    score: float  # 1.0 or 0.0 (or IoU for spatial grounding)
    iou: Optional[float] = None
    failure_category: Optional[str] = None
    reason: str


def compile_tasks(recipe: SceneGraphRecipe) -> List[EvaluationTask]:
    """Compile all 4 deterministic forensic tasks from a SceneGraphRecipe."""
    intact = recipe.intact_count
    popped_slots = [s for s in recipe.slots if s.state == 1]
    if not popped_slots:
        # Fallback if popped_ratio was set to 0.0: ask for slot 0 bounding box explicitly
        target_slot = recipe.slots[0]
        grounding_q = (
            "Return `[ymin, xmin, ymax, xmax]` (normalized 0-1000) for the top-left blister pocket."
        )
        all_popped_boxes = [target_slot.bbox_warped]
    else:
        target_slot = popped_slots[0]
        grounding_q = (
            "Return `[ymin, xmin, ymax, xmax]` (normalized 0-1000) for the empty popped blister pocket."
        )
        all_popped_boxes = [s.bbox_warped for s in popped_slots]

    tasks = [
        EvaluationTask(
            task_id=f"{recipe.recipe_id}_ocr",
            recipe_id=recipe.recipe_id,
            category="glare_micro_ocr",
            category_label="Glare-Resistant Micro-OCR",
            question="Extract the exact expiry date (`MM/YY`) stamped on the metallic crimp.",
            ground_truth=recipe.metadata.exp_date,
            ground_truth_display=recipe.metadata.exp_date,
            target_bbox_warped=recipe.text_fields["exp_date"].bbox_warped,
            failure_taxonomy_label="Glare Hallucination",
            degradation_bucket=recipe.degradation_bucket,
        ),
        EvaluationTask(
            task_id=f"{recipe.recipe_id}_count",
            recipe_id=recipe.recipe_id,
            category="spatial_counting",
            category_label="Spatial Counting & State",
            question="How many intact, unpopped tablets remain in this strip?",
            ground_truth=intact,
            ground_truth_display=str(intact),
            target_bbox_warped=None,
            all_target_bboxes=[s.bbox_warped for s in recipe.slots if s.state == 0],
            failure_taxonomy_label="Counting Error",
            degradation_bucket=recipe.degradation_bucket,
        ),
        EvaluationTask(
            task_id=f"{recipe.recipe_id}_dosage",
            recipe_id=recipe.recipe_id,
            category="dosage_safety",
            category_label="Dosage & Safety Verification",
            question="What is the exact dosage per tablet in milligrams?",
            ground_truth=recipe.metadata.dosage_mg,
            ground_truth_display=recipe.metadata.dosage_str,
            target_bbox_warped=recipe.text_fields["dosage"].bbox_warped,
            failure_taxonomy_label="Dosage Misread",
            degradation_bucket=recipe.degradation_bucket,
        ),
        EvaluationTask(
            task_id=f"{recipe.recipe_id}_grounding",
            recipe_id=recipe.recipe_id,
            category="spatial_grounding",
            category_label="2D Spatial Grounding",
            question=grounding_q,
            ground_truth=target_slot.bbox_warped,
            ground_truth_display=str(target_slot.bbox_warped),
            target_bbox_warped=target_slot.bbox_warped,
            all_target_bboxes=all_popped_boxes,
            failure_taxonomy_label="Spatial Grounding Miss",
            degradation_bucket=recipe.degradation_bucket,
        ),
    ]

    # When user defines custom sections, emit deterministic section-level inventory verification tasks
    if recipe.physics.custom_sections and recipe.sections:
        for sec in recipe.sections:
            sec_intact_boxes = [
                recipe.slots[idx].bbox_warped
                for idx in sec.slot_indices
                if idx < len(recipe.slots) and recipe.slots[idx].state == 0
            ]
            tasks.append(
                EvaluationTask(
                    task_id=f"{recipe.recipe_id}_sec_{sec.section_index}",
                    recipe_id=recipe.recipe_id,
                    category="section_inventory",
                    category_label=f"Section Count: {sec.name}",
                    question=f"How many intact tablets remain specifically inside section '{sec.name}'?",
                    ground_truth=sec.intact_count,
                    ground_truth_display=f"{sec.intact_count} ({sec.name})",
                    target_bbox_warped=sec.bbox_warped or None,
                    all_target_bboxes=sec_intact_boxes or ([sec.bbox_warped] if sec.bbox_warped else None),
                    failure_taxonomy_label="Counting Error",
                    degradation_bucket=recipe.degradation_bucket,
                )
            )
    return tasks


def normalize_expiry_date(text: str) -> Optional[str]:
    """Normalize diverse date formats (04/28, 04-2028, APR 28, 2028-04) into canonical MM/YY."""
    if not text:
        return None
    s = text.strip().lower()
    # Look for MM/YYYY or MM/YY or MM-YY or MM.YY
    m = re.search(r"\b(0?[1-9]|1[0-2])\s*[/\-\.]\s*(20)?(\d{2})\b", s)
    if m:
        mm = int(m.group(1))
        yy = int(m.group(3))
        return f"{mm:02d}/{yy:02d}"

    # Look for YYYY-MM or YYYY/MM
    m_iso = re.search(r"\b20(\d{2})\s*[/\-\.]\s*(0?[1-9]|1[0-2])\b", s)
    if m_iso:
        yy = int(m_iso.group(1))
        mm = int(m_iso.group(2))
        return f"{mm:02d}/{yy:02d}"

    # Look for Month Name + Year (e.g. APR 2028 or APR 28)
    m_txt = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"[\s/\-,]+(20)?(\d{2})\b",
        s,
    )
    if m_txt:
        mm_str = MONTH_MAP[m_txt.group(1)]
        yy = int(m_txt.group(3))
        return f"{mm_str}/{yy:02d}"

    return None


def parse_intact_count(text: str) -> Optional[int]:
    """Extract integer tablet count deterministically from response text."""
    if text is None:
        return None
    s = str(text).strip().lower()
    m = re.search(r"\b(\d{1,2})\b", s)
    if m:
        return int(m.group(1))
    for word, val in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", s):
            return val
    return None


def parse_dosage_mg(text: str) -> Optional[int]:
    """Numeric + unit parser ensuring '500 mg' != '50 mg' and converting grams if written '0.5 g'."""
    if not text:
        return None
    s = text.strip().lower()
    # Explicit mg match
    m_mg = re.search(r"\b(\d+(?:\.\d+)?)\s*mg\b", s)
    if m_mg:
        val = float(m_mg.group(1))
        return int(round(val))
    # Explicit g match (e.g., 0.5 g -> 500 mg, 1 g -> 1000 mg)
    m_g = re.search(r"\b(\d+(?:\.\d+)?)\s*g(?:rams?)?\b", s)
    if m_g:
        val = float(m_g.group(1)) * 1000.0
        return int(round(val))
    # Bare number fallback
    m_num = re.search(r"\b(\d+)\b", s)
    if m_num:
        return int(m_num.group(1))
    return None


def parse_bbox(text: str) -> Optional[List[int]]:
    """Extract [ymin, xmin, ymax, xmax] bounding box (supports 0..1000 ints or 0.0..1.0 floats)."""
    if not text:
        return None
    m_float = re.search(
        r"\[\s*(0?\.\d+|1(?:\.0+)?)\s*,\s*(0?\.\d+|1(?:\.0+)?)\s*,\s*(0?\.\d+|1(?:\.0+)?)\s*,\s*(0?\.\d+|1(?:\.0+)?)\s*\]",
        text,
    )
    if m_float:
        return [int(round(float(m_float.group(i)) * 1000.0)) for i in range(1, 5)]

    m = re.search(r"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]", text)
    if m:
        return [int(m.group(i)) for i in range(1, 5)]
    nums = re.findall(r"\b(\d{1,4})\b", text)
    if len(nums) >= 4:
        return [int(n) for n in nums[:4]]
    return None


def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    ay0, ax0, ay1, ax1 = box_a
    by0, bx0, by1, bx1 = box_b
    iy0 = max(ay0, by0)
    ix0 = max(ax0, bx0)
    iy1 = min(ay1, by1)
    ix1 = min(ax1, bx1)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    inter = float((iy1 - iy0) * (ix1 - ix0))
    area_a = float(max((ay1 - ay0) * (ax1 - ax0), 1))
    area_b = float(max((by1 - by0) * (bx1 - bx0), 1))
    return inter / max(area_a + area_b - inter, 1e-6)


def verify_response(task: EvaluationTask, raw_response: str) -> VerificationResult:
    """Deterministically verify a model response against task ground truth."""
    cat = task.category

    if cat == "glare_micro_ocr":
        norm = normalize_expiry_date(raw_response)
        expected = str(task.ground_truth)
        passed = (norm == expected)
        return VerificationResult(
            passed=passed,
            normalized_prediction=norm or "UNPARSEABLE",
            score=1.0 if passed else 0.0,
            failure_category=None if passed else "Glare Hallucination",
            reason=f"Parsed '{norm}' vs expected '{expected}'",
        )

    if cat in ("spatial_counting", "section_inventory"):
        pred_int = parse_intact_count(raw_response)
        expected_int = int(task.ground_truth)
        passed = (pred_int == expected_int)
        return VerificationResult(
            passed=passed,
            normalized_prediction=str(pred_int) if pred_int is not None else "UNPARSEABLE",
            score=1.0 if passed else 0.0,
            failure_category=None if passed else "Counting Error",
            reason=f"Parsed count {pred_int} vs expected {expected_int}",
        )

    if cat == "dosage_safety":
        pred_mg = parse_dosage_mg(raw_response)
        expected_mg = int(task.ground_truth)
        passed = (pred_mg == expected_mg)
        return VerificationResult(
            passed=passed,
            normalized_prediction=f"{pred_mg} mg" if pred_mg is not None else "UNPARSEABLE",
            score=1.0 if passed else 0.0,
            failure_category=None if passed else "Dosage Misread",
            reason=f"Parsed {pred_mg} mg vs expected {expected_mg} mg",
        )

    if cat == "spatial_grounding":
        pred_box = parse_bbox(raw_response)
        if pred_box is None:
            return VerificationResult(
                passed=False,
                normalized_prediction="UNPARSEABLE",
                score=0.0,
                iou=0.0,
                failure_category="Spatial Grounding Miss",
                reason="Could not parse 4 bounding box coordinates",
            )
        targets = task.all_target_bboxes or ([task.target_bbox_warped] if task.target_bbox_warped else [])
        best_iou = max((compute_iou(pred_box, tb) for tb in targets), default=0.0)
        passed = best_iou >= 0.75
        return VerificationResult(
            passed=passed,
            normalized_prediction=str(pred_box),
            score=round(best_iou, 4),
            iou=round(best_iou, 4),
            failure_category=None if passed else "Spatial Grounding Miss",
            reason=f"Best IoU={best_iou:.3f} (threshold >= 0.75)",
        )

    return VerificationResult(
        passed=False,
        normalized_prediction=raw_response,
        score=0.0,
        failure_category="Unknown",
        reason=f"Unsupported category {cat}",
    )
