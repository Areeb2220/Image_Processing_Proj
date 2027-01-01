"""
R-SCAN AI — Hospital-Grade Clinical PDF Report Generator (ReportLab)
Produces a downloadable multi-section PDF containing:
  - R-SCAN AI Header, Study ID, Module Badge, Timestamp
  - Patient & Acquisition Metadata Grid
  - Side-by-Side Original Scan + AI Overlay Composite Image
  - Structured Findings & Measurements Table
  - Model Provenance & Validation Metrics Summary
  - Prominent Clinical Decision Support / Non-Diagnostic Limitations Disclaimer
"""

import io
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.config import BACKEND_DIR

SLATE_DARK = colors.HexColor("#0B1016")
SLATE_PANEL = colors.HexColor("#121922")
SLATE_BORDER = colors.HexColor("#CBD5E1")
SLATE_MUTED = colors.HexColor("#475569")
CYAN = colors.HexColor("#0891B2")
SKY = colors.HexColor("#0284C7")
ROSE = colors.HexColor("#BE123C")
AMBER = colors.HexColor("#B45309")
EMERALD = colors.HexColor("#047857")
LIGHT_BG = colors.HexColor("#F8FAFC")


def _resolve_static(url: str) -> Path:
    rel = url.lstrip("/")
    return BACKEND_DIR / rel


def _composite_overlay_png(orig_url: str, overlay_url: str | None) -> io.BytesIO:
    orig_p = _resolve_static(orig_url)
    orig = cv2.imread(str(orig_p), cv2.IMREAD_COLOR)
    if orig is None:
        orig = np.zeros((320, 320, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    if overlay_url:
        ov_p = _resolve_static(overlay_url)
        if ov_p.exists():
            ov = cv2.imread(str(ov_p), cv2.IMREAD_UNCHANGED)
            if ov is not None and ov.ndim == 3 and ov.shape[2] == 4:
                ov = cv2.resize(ov, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                ov_rgb = cv2.cvtColor(ov[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
                alpha = (ov[:, :, 3:4].astype(np.float32)) / 255.0
                rgb = (rgb.astype(np.float32) * (1.0 - alpha) + ov_rgb * alpha).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    buf.seek(0)
    return buf


def _orig_png(orig_url: str) -> io.BytesIO:
    orig_p = _resolve_static(orig_url)
    buf = io.BytesIO()
    if orig_p.exists():
        Image.open(str(orig_p)).convert("RGB").save(buf, format="PNG")
    else:
        Image.new("RGB", (320, 320), (15, 23, 42)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def generate_study_pdf(study: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"R-SCAN AI Report — {study['id']}",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("TitleS", parent=styles["Heading1"], fontSize=18, textColor=SLATE_DARK, spaceAfter=2)
    sub_s = ParagraphStyle("SubS", parent=styles["Normal"], fontSize=9, textColor=SLATE_MUTED, spaceAfter=6)
    sec_s = ParagraphStyle("SecS", parent=styles["Heading2"], fontSize=11, textColor=CYAN if study["module"] == "kidney" else SKY, spaceBefore=10, spaceAfter=4)
    body_s = ParagraphStyle("BodyS", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1E293B"))
    disc_s = ParagraphStyle("DiscS", parent=styles["Normal"], fontSize=7.5, leading=10.5, textColor=colors.HexColor("#7F1D1D"))

    story = []

    # Header bar
    module_title = "Renal CT Imaging Module" if study["module"] == "kidney" else "Lumbar Spine MRI Module"
    sev_color = {"normal": EMERALD, "mild": SKY, "moderate": AMBER, "severe": ROSE}.get(study.get("severity", "mild"), SLATE_MUTED)

    hdr_table = Table(
        [[
            Paragraph(f"<b>R-SCAN AI</b> &nbsp;<font size='9' color='#64748B'>| {module_title}</font>", title_s),
            Paragraph(
                f"<font size='8' color='#475569'>STUDY ID</font><br/><b>{study['id']}</b><br/>"
                f"<font size='7' color='#64748B'>{study['created_at'][:19].replace('T', ' ')} UTC</font>",
                ParagraphStyle("RightH", parent=body_s, alignment=2),
            ),
        ]],
        colWidths=[118 * mm, 64 * mm],
    )
    hdr_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(hdr_table)
    story.append(HRFlowable(width="100%", thickness=1.5, color=CYAN if study["module"] == "kidney" else SKY, spaceAfter=6))

    # Metadata Grid
    meta_rows = [
        ["Patient ID", str(study.get("patient_id") or "ANON"), "Age / Sex", f"{study.get('patient_age', 'N/A')} / {study.get('patient_sex', 'U')}"],
        ["Source File", str(study.get("filename", ""))[:32], "Format / Modality", f"{study.get('file_format')} · {study.get('modality')}"],
        ["Dataset / Origin", str(study.get("source_dataset") or "Upload"), "Calibration", f"{study.get('pixel_spacing_mm', '—')} mm/px ({study.get('calibration_source', 'Est.')})"],
        ["Primary Impression", str(study.get("summary_label")), "AI Confidence", f"{float(study.get('confidence', 0)) * 100:.1f}% · Severity: {str(study.get('severity', '')).upper()}"],
    ]
    mt = Table(meta_rows, colWidths=[30 * mm, 61 * mm, 32 * mm, 59 * mm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("GRID", (0, 0), (-1, -1), 0.4, SLATE_BORDER),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (0, -1), SLATE_MUTED),
        ("TEXTCOLOR", (2, 0), (2, -1), SLATE_MUTED),
        ("TEXTCOLOR", (3, 3), (3, 3), sev_color),
        ("FONTNAME", (3, 3), (3, 3), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(mt)

    # Visual Scan Comparison
    story.append(Paragraph("1. Visual Analysis — Original Scan vs. AI Segmentation Overlay", sec_s))
    orig_buf = _orig_png(study["original_url"])
    comp_buf = _composite_overlay_png(study["original_url"], study.get("overlay_url"))
    img_table = Table(
        [
            [RLImage(orig_buf, width=78 * mm, height=78 * mm), RLImage(comp_buf, width=78 * mm, height=78 * mm)],
            [
                Paragraph("<b>Original Input Scan</b> (Normalized Grayscale)", ParagraphStyle("Cap1", parent=sub_s, alignment=1, fontSize=8)),
                Paragraph("<b>AI Overlay</b> (Detected Regions & Measurements)", ParagraphStyle("Cap2", parent=sub_s, alignment=1, fontSize=8)),
            ],
        ],
        colWidths=[91 * mm, 91 * mm],
    )
    img_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
    ]))
    story.append(img_table)

    # Structured Findings Table
    story.append(Paragraph("2. Structured Findings & Quantitative Measurements", sec_s))
    f_rows = [["Region / Level", "Finding", "Severity", "Conf.", "Measurements / Notes"]]
    for f in study.get("findings", [])[:8]:
        f_rows.append([
            Paragraph(f"<b>{f.get('label', '')}</b>", body_s),
            Paragraph(str(f.get("title", "")), body_s),
            str(f.get("severity", "")).upper(),
            f"{float(f.get('confidence', 0)) * 100:.0f}%",
            Paragraph(str(f.get("detail", "")), body_s),
        ])
    ft = Table(f_rows, colWidths=[28 * mm, 44 * mm, 19 * mm, 14 * mm, 77 * mm], repeatRows=1)
    ft.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_PANEL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.8),
        ("FONTSIZE", (0, 1), (-1, -1), 7.4),
        ("GRID", (0, 0), (-1, -1), 0.35, SLATE_BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(ft)

    # Extra Ground-Truth Verification (if KSSD2025/RenSeg sample)
    gt_val = (study.get("measurements") or {}).get("ground_truth_validation")
    if gt_val:
        story.append(Spacer(1, 5))
        gt_tbl = Table([[
            f"GT Dice Score: {gt_val['dice_score']:.3f}",
            f"GT IoU: {gt_val['iou_score']:.3f}",
            f"Pred vs GT Diam: {gt_val['pred_diameter_mm']:.1f} / {gt_val['gt_diameter_mm']:.1f} mm",
            f"Error (MAE): {gt_val['diameter_error_mm']:.2f} mm",
        ]], colWidths=[45.5 * mm] * 4)
        gt_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECFEFF")),
            ("BOX", (0, 0), (-1, -1), 0.6, CYAN),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(gt_tbl)

    # Model Provenance
    story.append(Paragraph("3. Model Provenance & Research Methodology", sec_s))
    prov_text = (
        f"<b>Active Model Version:</b> {study.get('model_version', 'rscan-v1.0')} &nbsp;|&nbsp; "
        f"<b>Pipeline:</b> {'Kidney CT (RenalClassifierNet + AttentionUNet2D trained on de-overlaid RenSeg-KidneyCT + KSSD2025)' if study['module'] == 'kidney' else 'Lumbar Spine MRI (Morphometric CSF/Disc Profiler + SPIDER Patient-Wise Random Forest Ensemble)'}. "
        "Dimensions computed from calibrated pixel spacing; 3D stone volume requires complete isotropic DICOM series."
    )
    story.append(Paragraph(prov_text, body_s))
    story.append(Spacer(1, 6))

    # Disclaimer box
    disc_tbl = Table([[
        Paragraph(
            "<b>CLINICAL DECISION SUPPORT & LIMITATIONS DISCLAIMER:</b> This report was generated automatically by "
            "<b>R-SCAN AI</b>, an academic medical imaging research prototype. It is <b>NOT</b> a certified medical device "
            "and <b>does NOT constitute a clinical diagnosis</b>. All automated localizations, lesion measurements, Pfirrmann "
            "grades, and stenosis assessments must be independently reviewed and confirmed by a qualified radiologist or clinician.",
            disc_s,
        )
    ]], colWidths=[182 * mm])
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF1F2")),
        ("BOX", (0, 0), (-1, -1), 0.75, ROSE),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(disc_tbl)

    doc.build(story)
    buf.seek(0)
    return buf.read()
