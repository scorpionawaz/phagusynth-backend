"""Live Benchmark PDF Report Generator (Vector ReportLab + Pillow Fallback).

Produces clean, easy-to-read A4 PDF reports with minimal top-page summary details
(Website Name, Model Name, Model ID, Test Time/Date, Images Passed, Accuracy)
and per-image thumbnail + green/red diff tables highlighting exact correct and
incorrect extracted values.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


_CAT_SHORT = {
    "glare_micro_ocr": "Expiry Date (OCR)",
    "spatial_counting": "Intact Pills",
    "dosage_safety": "Dosage",
    "spatial_grounding": "Pocket BBox",
    "section_inventory": "Section Count",
}


def _short_label(cat: str, fallback: str = "") -> str:
    return _CAT_SHORT.get(cat, fallback or cat)


def _compute_image_pass_stats(scans: List[Dict[str, Any]]) -> tuple[int, int, int, int]:
    """Return (images_passed, total_images, tasks_passed, total_tasks)."""
    total_imgs = len(scans)
    imgs_passed = 0
    tasks_passed = 0
    total_tasks = 0
    for sc in scans:
        img_ok = True
        for t in sc.get("tasks", []):
            preds = t.get("predictions", [])
            for p in preds:
                total_tasks += 1
                if p.get("passed"):
                    tasks_passed += 1
                else:
                    img_ok = False
        if img_ok and sc.get("tasks"):
            imgs_passed += 1
    return imgs_passed, total_imgs, tasks_passed, total_tasks


def _format_failure_short(pred: Dict[str, Any]) -> str:
    if pred.get("passed"):
        iou = pred.get("iou")
        return f"PASS (IoU {iou:.2f})" if isinstance(iou, (int, float)) else "PASS"
    fc = pred.get("failure_category") or "Mismatch"
    raw = str(pred.get("raw_response") or "")
    if raw.startswith("API_ERROR:"):
        return "FAIL (API Error)"
    iou = pred.get("iou")
    if isinstance(iou, (int, float)):
        return f"WRONG ({fc}, IoU {iou:.2f})"
    return f"WRONG ({fc})"


def generate_arena_pdf_report(
    report_obj: Dict[str, Any],
    arena_dir: Path,
    out_pdf_path: Path,
) -> Path:
    """Render an A4 PDF benchmark report with embedded strip photos and red/green comparison tables."""
    try:
        return _render_pdf_reportlab(report_obj, arena_dir, out_pdf_path)
    except ImportError:
        return _render_pdf_pillow(report_obj, arena_dir, out_pdf_path)


def _render_pdf_reportlab(
    report_obj: Dict[str, Any],
    arena_dir: Path,
    out_pdf_path: Path,
) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image as RLImage,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    scans = report_obj.get("scans", [])
    imgs_passed, total_imgs, tasks_passed, total_tasks = _compute_image_pass_stats(scans)
    acc_pct = round((tasks_passed / total_tasks) * 100.0, 1) if total_tasks > 0 else 0.0

    sb = report_obj.get("scoreboard") or []
    if sb:
        model_names = ", ".join(str(m.get("model_name", m.get("model_id", ""))) for m in sb)
        model_ids = ", ".join(str(m.get("model_id", "")) for m in sb)
    else:
        ids = report_obj.get("models") or ["gemini-3.5-flash-lite"]
        model_names = ", ".join(ids)
        model_ids = ", ".join(ids)

    ts = float(report_obj.get("generated_at_unix") or datetime.now().timestamp())
    dt_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

    doc = SimpleDocTemplate(
        str(out_pdf_path),
        pagesize=A4,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.42 * inch,
        bottomMargin=0.42 * inch,
        title="PhaguSynth Live VLM Benchmark Report",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle(
        "TitleBar",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=20,
        textColor=colors.HexColor("#0F172A"),
    )
    st_sub = ParagraphStyle(
        "SubBar",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
    )
    st_meta_lbl = ParagraphStyle(
        "MetaLbl",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#475569"),
    )
    st_meta_val = ParagraphStyle(
        "MetaVal",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#0F172A"),
    )
    st_card_hdr = ParagraphStyle(
        "CardHdr",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#0F172A"),
    )
    st_cell = ParagraphStyle(
        "Cell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#0F172A"),
    )
    st_cell_ok = ParagraphStyle(
        "CellOk",
        parent=st_cell,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#166534"),
    )
    st_cell_bad = ParagraphStyle(
        "CellBad",
        parent=st_cell,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#991B1B"),
    )
    st_hdr_cell = ParagraphStyle(
        "HdrCell",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )

    story: List[Any] = []

    # Minimal clean top header + 6-cell KPI block
    story.append(Paragraph("PhaguSynth — Live VLM Benchmark Report", st_title))
    story.append(Paragraph(f"Adversarial Pharmaceutical Packaging Evaluation · Run ID: {report_obj.get('run_id', '-')}", st_sub))
    story.append(Spacer(1, 10))

    meta_table_data = [
        [
            Paragraph("WEBSITE NAME", st_meta_lbl),
            Paragraph("MODEL NAME", st_meta_lbl),
            Paragraph("MODEL ID", st_meta_lbl),
        ],
        [
            Paragraph("PhaguSynth", st_meta_val),
            Paragraph(model_names, st_meta_val),
            Paragraph(model_ids, st_meta_val),
        ],
        [
            Paragraph("TEST DATE & TIME", st_meta_lbl),
            Paragraph("IMAGES PASSED", st_meta_lbl),
            Paragraph("ACCURACY", st_meta_lbl),
        ],
        [
            Paragraph(dt_str, st_meta_val),
            Paragraph(f"{imgs_passed} / {total_imgs} Images", ParagraphStyle("ImgPassVal", parent=st_meta_val, textColor=colors.HexColor("#166534" if imgs_passed == total_imgs else "#B45309"))),
            Paragraph(f"{acc_pct:.1f}% ({tasks_passed}/{total_tasks} checks)", ParagraphStyle("AccVal", parent=st_meta_val, textColor=colors.HexColor("#166534" if acc_pct >= 80 else "#991B1B"))),
        ],
    ]
    meta_tbl = Table(meta_table_data, colWidths=[2.3 * inch, 2.5 * inch, 2.55 * inch])
    meta_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#F1F5F9")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.white),
            ("BACKGROUND", (0, 3), (-1, 3), colors.white),
            ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 14))

    multi_model = len(sb) > 1 or len(report_obj.get("models") or []) > 1

    # Per-image section: Photo Left + Color-Coded Red/Green Diff Table Alongside Right
    for sc in scans:
        img_idx = sc.get("image_index", "?")
        brand = sc.get("brand_name", "UNKNOWN")
        img_filename = Path(str(sc.get("image_url", ""))).name
        img_path = arena_dir / img_filename

        tasks = sc.get("tasks", [])
        n_ok = 0
        n_tot = 0
        for t in tasks:
            for p in t.get("predictions", []):
                n_tot += 1
                if p.get("passed"):
                    n_ok += 1
        img_all_ok = n_tot > 0 and n_ok == n_tot

        badge_text = f"ALL PASSED ({n_ok}/{n_tot})" if img_all_ok else f"ISSUES FOUND ({n_ok}/{n_tot} passed)"
        badge_style = st_cell_ok if img_all_ok else st_cell_bad
        badge_bg = colors.HexColor("#DCFCE7" if img_all_ok else "#FEE2E2")

        # Card header strip
        hdr_tbl = Table(
            [[
                Paragraph(f"Image #{img_idx} · {brand} ({sc.get('dosage_str', '')})", st_card_hdr),
                Paragraph(badge_text, ParagraphStyle("BadgeR", parent=badge_style, alignment=2)),
            ]],
            colWidths=[5.15 * inch, 2.2 * inch],
        )
        hdr_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#F8FAFC")),
                ("BACKGROUND", (1, 0), (1, 0), badge_bg),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ])
        )

        # Left column: Embedded actual rendered JPEG
        if img_path.exists():
            rl_img: Any = RLImage(str(img_path), width=2.3 * inch, height=1.53 * inch)
        else:
            rl_img = Paragraph("Image missing", st_sub)

        # Right column: Color-coded diff table
        if multi_model:
            rows_data: List[List[Any]] = [[
                Paragraph("Model", st_hdr_cell),
                Paragraph("Check", st_hdr_cell),
                Paragraph("Actual", st_hdr_cell),
                Paragraph("Recognized", st_hdr_cell),
                Paragraph("Result", st_hdr_cell),
            ]]
            col_w = [0.85 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 1.15 * inch]
        else:
            rows_data = [[
                Paragraph("Check", st_hdr_cell),
                Paragraph("Actual (Truth)", st_hdr_cell),
                Paragraph("Recognized Value", st_hdr_cell),
                Paragraph("Status", st_hdr_cell),
            ]]
            col_w = [1.15 * inch, 1.2 * inch, 1.2 * inch, 1.3 * inch]

        row_styles: List[Any] = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]

        r_idx = 1
        for t in tasks:
            lbl = _short_label(str(t.get("category", "")), str(t.get("category_label", "")))
            gt = str(t.get("ground_truth", "-"))
            for p in t.get("predictions", []):
                ok = bool(p.get("passed"))
                recog = str(p.get("normalized_prediction") or p.get("raw_response") or "-")
                if len(recog) > 48:
                    recog = recog[:45] + "..."
                status_str = _format_failure_short(p)
                st_res = st_cell_ok if ok else st_cell_bad
                bg_row = colors.HexColor("#DCFCE7" if ok else "#FEE2E2")
                bg_rec = colors.HexColor("#BBF7D0" if ok else "#FCA5A5")

                if multi_model:
                    m_short = str(p.get("model_name") or p.get("model_id") or "")
                    rows_data.append([
                        Paragraph(m_short, st_cell),
                        Paragraph(lbl, st_cell),
                        Paragraph(gt, st_cell),
                        Paragraph(recog, st_res),
                        Paragraph(status_str, st_res),
                    ])
                    rec_col = 3
                else:
                    rows_data.append([
                        Paragraph(lbl, st_cell),
                        Paragraph(gt, st_cell),
                        Paragraph(recog, st_res),
                        Paragraph(status_str, st_res),
                    ])
                    rec_col = 2

                row_styles.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg_row))
                row_styles.append(("BACKGROUND", (rec_col, r_idx), (rec_col, r_idx), bg_rec))
                r_idx += 1

        diff_tbl = Table(rows_data, colWidths=col_w)
        diff_tbl.setStyle(TableStyle(row_styles))

        body_tbl = Table([[rl_img, diff_tbl]], colWidths=[2.45 * inch, 4.9 * inch])
        body_tbl.setStyle(
            TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ])
        )

        story.append(KeepTogether([hdr_tbl, body_tbl, Spacer(1, 10)]))

    doc.build(story)
    return out_pdf_path


def _render_pdf_pillow(
    report_obj: Dict[str, Any],
    arena_dir: Path,
    out_pdf_path: Path,
) -> Path:
    """Zero-dependency fallback multi-page A4 PDF renderer using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1240, 1754
    font = ImageFont.load_default()
    scans = report_obj.get("scans", [])
    imgs_passed, total_imgs, tasks_passed, total_tasks = _compute_image_pass_stats(scans)
    acc_pct = round((tasks_passed / total_tasks) * 100.0, 1) if total_tasks > 0 else 0.0
    sb = report_obj.get("scoreboard") or []
    model_names = ", ".join(str(m.get("model_name", m.get("model_id", ""))) for m in sb) or ", ".join(report_obj.get("models") or [])
    model_ids = ", ".join(str(m.get("model_id", "")) for m in sb) or ", ".join(report_obj.get("models") or [])

    pages: List[Image.Image] = []
    cur = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(cur)

    draw.text((48, 36), f"PhaguSynth — Live VLM Benchmark Report ({model_names} / {model_ids})", fill=(15, 23, 42), font=font)
    draw.text((48, 60), f"Images Passed: {imgs_passed}/{total_imgs}   |   Accuracy: {acc_pct:.1f}% ({tasks_passed}/{total_tasks})", fill=(22, 101, 52), font=font)
    y = 100

    for sc in scans:
        if y + 260 > H - 40:
            pages.append(cur)
            cur = Image.new("RGB", (W, H), (255, 255, 255))
            draw = ImageDraw.Draw(cur)
            y = 48

        img_path = arena_dir / Path(str(sc.get("image_url", ""))).name
        draw.rectangle([48, y, W - 48, y + 235], outline=(203, 213, 225), width=2)
        draw.text((64, y + 10), f"Image #{sc.get('image_index')} · {sc.get('brand_name')} ({sc.get('dosage_str')})", fill=(15, 23, 42), font=font)
        if img_path.exists():
            thumb = Image.open(img_path).convert("RGB").resize((280, 186))
            cur.paste(thumb, (64, y + 36))

        ry = y + 38
        for t in sc.get("tasks", []):
            lbl = _short_label(str(t.get("category", "")), str(t.get("category_label", "")))
            gt = str(t.get("ground_truth", "-"))
            for p in t.get("predictions", []):
                ok = bool(p.get("passed"))
                bg = (220, 252, 231) if ok else (254, 226, 226)
                fg = (22, 101, 52) if ok else (153, 27, 27)
                draw.rectangle([365, ry, W - 64, ry + 34], fill=bg, outline=(203, 213, 225))
                recog = str(p.get("normalized_prediction") or "-")[:32]
                draw.text((376, ry + 10), f"{lbl} | Truth: {gt} | Got: {recog} | {_format_failure_short(p)}", fill=fg, font=font)
                ry += 38
        y += 252

    pages.append(cur)
    pages[0].save(str(out_pdf_path), format="PDF", save_all=True, append_images=pages[1:])
    return out_pdf_path
