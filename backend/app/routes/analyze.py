"""Analysis Routes — Separate Kidney CT & Spine MRI Endpoints"""

import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import BACKEND_DIR, DATA_DIR, UPLOADS_DIR
from app.database import insert_study
from app.ml.dicom_nifti_io import load_medical_image
from app.ml.kidney_pipeline import KidneyPipeline
from app.ml.spine_pipeline import SpinePipeline

router = APIRouter(prefix="/api/analyze", tags=["analyze"])

_kidney_pipe: Optional[KidneyPipeline] = None
_spine_pipe: Optional[SpinePipeline] = None


def get_kidney_pipeline() -> KidneyPipeline:
    global _kidney_pipe
    if _kidney_pipe is None:
        _kidney_pipe = KidneyPipeline()
    return _kidney_pipe


def get_spine_pipeline() -> SpinePipeline:
    global _spine_pipe
    if _spine_pipe is None:
        _spine_pipe = SpinePipeline()
    return _spine_pipe


def _find_sample(module: str, sample_id: str) -> Optional[Dict[str, Any]]:
    p = DATA_DIR / f"{module}_samples.json"
    if not p.exists():
        return None
    for item in json.loads(p.read_text()):
        if item["id"] == sample_id:
            return item
    return None


@router.post("/kidney")
async def analyze_kidney(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    patient_id: str = Form(default="RSCAN-K01"),
    patient_age: str = Form(default="N/A"),
    patient_sex: str = Form(default="U"),
    pixel_spacing_mm: Optional[float] = Form(default=None),
    slice_index: Optional[int] = Form(default=None),
):
    if file is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide either an uploaded CT scan file or a sample_id.")

    study_id = f"RSK-{uuid.uuid4().hex[:8].upper()}"
    study_dir = UPLOADS_DIR / study_id
    study_dir.mkdir(parents=True, exist_ok=True)

    gt_mask_path: Optional[Path] = None
    gt_mask_url: Optional[str] = None
    source_dataset = "User Upload"
    modality = "Axial CT"

    if sample_id:
        sample = _find_sample("kidney", sample_id)
        if not sample:
            raise HTTPException(status_code=404, detail=f"Kidney sample '{sample_id}' not found.")
        src_img = BACKEND_DIR / sample["image_url"].lstrip("/")
        if not src_img.exists():
            raise HTTPException(status_code=404, detail="Sample image file missing on disk.")
        input_path = study_dir / f"input_{sample['original_filename']}"
        shutil.copy2(src_img, input_path)
        filename = sample["original_filename"]
        source_dataset = sample["source"]
        modality = sample["modality"]
        if pixel_spacing_mm is None:
            pixel_spacing_mm = float(sample.get("pixel_spacing_mm", 0.65))
        if sample.get("mask_url"):
            candidate = BACKEND_DIR / sample["mask_url"].lstrip("/")
            if candidate.exists():
                gt_mask_path = candidate
                gt_mask_url = sample["mask_url"]
    else:
        assert file is not None
        filename = file.filename or "kidney_scan.png"
        safe_name = filename.replace("/", "_").replace("\\", "_")
        input_path = study_dir / f"input_{safe_name}"
        content = await file.read()
        input_path.write_bytes(content)

    try:
        loaded = load_medical_image(
            input_path,
            study_dir=study_dir,
            module="kidney",
            user_pixel_spacing_mm=pixel_spacing_mm,
            slice_index=slice_index,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode medical scan '{filename}': {e}")

    pipe = get_kidney_pipeline()
    result = pipe.analyze(
        gray_uint8=loaded["gray_uint8"],
        study_dir=study_dir,
        pixel_spacing_mm=loaded["pixel_spacing_mm"],
        hu_array=loaded["hu_array"],
        gt_mask_path=gt_mask_path,
    )

    study = insert_study({
        "id": study_id,
        "module": "kidney",
        "patient_id": patient_id.strip() or "ANON",
        "patient_age": patient_age.strip() or "N/A",
        "patient_sex": patient_sex.strip() or "U",
        "filename": filename,
        "file_format": loaded["file_format"],
        "modality": modality,
        "source_dataset": source_dataset,
        "original_url": f"/static/uploads/{study_id}/original.png",
        "overlay_url": f"/static/uploads/{study_id}/overlay.png",
        "mask_url": f"/static/uploads/{study_id}/mask.png",
        "gt_mask_url": gt_mask_url,
        "slices": loaded["slice_urls"],
        "summary_label": result["summary_label"],
        "severity": result["severity"],
        "confidence": result["confidence"],
        "pixel_spacing_mm": loaded["pixel_spacing_mm"],
        "calibration_source": loaded["calibration_source"],
        "findings": result["findings"],
        "measurements": result["measurements"],
        "model_version": result["model_version"],
        "metadata": loaded["metadata"],
    })
    return study


@router.post("/spine")
async def analyze_spine(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    patient_id: str = Form(default="RSCAN-S01"),
    patient_age: str = Form(default="N/A"),
    patient_sex: str = Form(default="U"),
    sequence: str = Form(default="T2"),
    pixel_spacing_mm: Optional[float] = Form(default=None),
    slice_index: Optional[int] = Form(default=None),
):
    if file is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide either an uploaded MRI file or a sample_id.")

    study_id = f"RSS-{uuid.uuid4().hex[:8].upper()}"
    study_dir = UPLOADS_DIR / study_id
    study_dir.mkdir(parents=True, exist_ok=True)

    source_dataset = "User Upload"
    modality = f"Sagittal {sequence.upper()}-Weighted MRI"

    if sample_id:
        sample = _find_sample("spine", sample_id)
        if not sample:
            raise HTTPException(status_code=404, detail=f"Spine sample '{sample_id}' not found.")
        src_img = BACKEND_DIR / sample["image_url"].lstrip("/")
        if not src_img.exists():
            raise HTTPException(status_code=404, detail="Sample MRI file missing on disk.")
        input_path = study_dir / f"input_{sample['original_filename']}"
        shutil.copy2(src_img, input_path)
        filename = sample["original_filename"]
        source_dataset = sample["source"]
        modality = sample["modality"]
        if pixel_spacing_mm is None:
            pixel_spacing_mm = float(sample.get("pixel_spacing_mm", 0.625))
    else:
        assert file is not None
        filename = file.filename or "spine_mri.png"
        safe_name = filename.replace("/", "_").replace("\\", "_")
        input_path = study_dir / f"input_{safe_name}"
        input_path.write_bytes(await file.read())

    try:
        loaded = load_medical_image(
            input_path,
            study_dir=study_dir,
            module="spine",
            user_pixel_spacing_mm=pixel_spacing_mm,
            slice_index=slice_index,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode MRI scan '{filename}': {e}")

    pipe = get_spine_pipeline()
    result = pipe.analyze(
        gray_uint8=loaded["gray_uint8"],
        study_dir=study_dir,
        pixel_spacing_mm=loaded["pixel_spacing_mm"],
        sequence=sequence,
    )

    study = insert_study({
        "id": study_id,
        "module": "spine",
        "patient_id": patient_id.strip() or "ANON",
        "patient_age": patient_age.strip() or "N/A",
        "patient_sex": patient_sex.strip() or "U",
        "filename": filename,
        "file_format": loaded["file_format"],
        "modality": modality,
        "source_dataset": source_dataset,
        "original_url": f"/static/uploads/{study_id}/original.png",
        "overlay_url": f"/static/uploads/{study_id}/overlay.png",
        "mask_url": None,
        "gt_mask_url": None,
        "slices": loaded["slice_urls"],
        "summary_label": result["summary_label"],
        "severity": result["severity"],
        "confidence": result["confidence"],
        "pixel_spacing_mm": loaded["pixel_spacing_mm"],
        "calibration_source": loaded["calibration_source"],
        "findings": result["findings"],
        "measurements": result["measurements"],
        "model_version": result["model_version"],
        "metadata": loaded["metadata"],
    })
    return study
