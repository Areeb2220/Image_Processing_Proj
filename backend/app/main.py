"""
R-SCAN AI — FastAPI Application Entrypoint
Serves both separated Kidney CT and Spine MRI pipelines, DICOM/NIfTI I/O,
PDF Report Generation, Research Benchmarks, and Static Scan/Overlay Assets.
"""

import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import BACKEND_DIR, CORS_ORIGINS, DATA_DIR, STATIC_DIR, UPLOADS_DIR
from app.database import count_studies, init_db, insert_study
from app.ml.dicom_nifti_io import load_medical_image
from app.routes import analyze, dashboard, evaluation, reports


def _seed_showcase_studies() -> None:
    """Seed 2 real analyzed showcase studies on first boot (1 KSSD2025 CT + 1 Lumbar MRI)."""
    if count_studies() > 0:
        return

    # 1) Kidney CT showcase (KSSD2025 stone case)
    k_samples_p = DATA_DIR / "kidney_samples.json"
    if k_samples_p.exists():
        ks = json.loads(k_samples_p.read_text())
        if ks:
            sample = ks[0]
            sid = "RSK-DEMO0001"
            sdir = UPLOADS_DIR / sid
            sdir.mkdir(parents=True, exist_ok=True)
            src = BACKEND_DIR / sample["image_url"].lstrip("/")
            if src.exists():
                inp = sdir / f"input_{sample['original_filename']}"
                shutil.copy2(src, inp)
                loaded = load_medical_image(inp, sdir, module="kidney", user_pixel_spacing_mm=sample.get("pixel_spacing_mm", 0.65))
                gt_p = BACKEND_DIR / sample["mask_url"].lstrip("/") if sample.get("mask_url") else None
                res = analyze.get_kidney_pipeline().analyze(
                    gray_uint8=loaded["gray_uint8"],
                    study_dir=sdir,
                    pixel_spacing_mm=loaded["pixel_spacing_mm"],
                    hu_array=loaded["hu_array"],
                    gt_mask_path=gt_p,
                )
                insert_study({
                    "id": sid,
                    "module": "kidney",
                    "patient_id": "KSSD-REF-01",
                    "patient_age": "48",
                    "patient_sex": "M",
                    "filename": sample["original_filename"],
                    "file_format": loaded["file_format"],
                    "modality": sample["modality"],
                    "source_dataset": sample["source"],
                    "original_url": f"/static/uploads/{sid}/original.png",
                    "overlay_url": f"/static/uploads/{sid}/overlay.png",
                    "mask_url": f"/static/uploads/{sid}/mask.png",
                    "gt_mask_url": sample.get("mask_url"),
                    "slices": [],
                    "summary_label": res["summary_label"],
                    "severity": res["severity"],
                    "confidence": res["confidence"],
                    "pixel_spacing_mm": loaded["pixel_spacing_mm"],
                    "calibration_source": "KSSD2025 Reference Calibration",
                    "findings": res["findings"],
                    "measurements": res["measurements"],
                    "model_version": res["model_version"],
                    "metadata": loaded["metadata"],
                })

    # 2) Spine MRI showcase (L4-L5 Herniation)
    s_samples_p = DATA_DIR / "spine_samples.json"
    if s_samples_p.exists():
        ss = json.loads(s_samples_p.read_text())
        chosen = next((x for x in ss if "herniation" in x["id"]), ss[0] if ss else None)
        if chosen:
            sid = "RSS-DEMO0002"
            sdir = UPLOADS_DIR / sid
            sdir.mkdir(parents=True, exist_ok=True)
            src = BACKEND_DIR / chosen["image_url"].lstrip("/")
            if src.exists():
                inp = sdir / f"input_{chosen['original_filename']}"
                shutil.copy2(src, inp)
                loaded = load_medical_image(inp, sdir, module="spine", user_pixel_spacing_mm=chosen.get("pixel_spacing_mm", 0.625))
                res = analyze.get_spine_pipeline().analyze(
                    gray_uint8=loaded["gray_uint8"],
                    study_dir=sdir,
                    pixel_spacing_mm=loaded["pixel_spacing_mm"],
                    sequence="T2",
                )
                insert_study({
                    "id": sid,
                    "module": "spine",
                    "patient_id": "SPIDER-REF-02",
                    "patient_age": "54",
                    "patient_sex": "F",
                    "filename": chosen["original_filename"],
                    "file_format": loaded["file_format"],
                    "modality": chosen["modality"],
                    "source_dataset": chosen["source"],
                    "original_url": f"/static/uploads/{sid}/original.png",
                    "overlay_url": f"/static/uploads/{sid}/overlay.png",
                    "mask_url": None,
                    "gt_mask_url": None,
                    "slices": [],
                    "summary_label": res["summary_label"],
                    "severity": res["severity"],
                    "confidence": res["confidence"],
                    "pixel_spacing_mm": loaded["pixel_spacing_mm"],
                    "calibration_source": "SPIDER Median Spacing (0.625 mm/px)",
                    "findings": res["findings"],
                    "measurements": res["measurements"],
                    "model_version": res["model_version"],
                    "metadata": loaded["metadata"],
                })


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Eagerly load both AI pipelines so first request is instant
    kp = analyze.get_kidney_pipeline()
    sp = analyze.get_spine_pipeline()
    if kp.ready and sp.ready:
        _seed_showcase_studies()
    yield


app = FastAPI(
    title="R-SCAN AI API",
    description="AI-Powered Renal & Spinal Imaging Intelligence System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS + ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(dashboard.router)
app.include_router(analyze.router)
app.include_router(reports.router)
app.include_router(evaluation.router)


@app.get("/api/health")
def health():
    kp = analyze.get_kidney_pipeline()
    sp = analyze.get_spine_pipeline()
    return {
        "status": "ok",
        "service": "R-SCAN AI Backend",
        "version": "1.0.0",
        "models": {
            "kidney_classifier_ready": kp.cls_model is not None,
            "kidney_segmenter_ready": kp.seg_model is not None,
            "spine_grader_ready": sp.ready,
        },
    }
