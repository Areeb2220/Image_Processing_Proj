"""Studies & PDF Report Generation Routes"""

import shutil
from typing import Optional

from fastapi import APIRouter, HTTPException, Response

from app.config import UPLOADS_DIR
from app.database import delete_study, get_study, list_studies
from app.ml.pdf_report import generate_study_pdf

router = APIRouter(prefix="/api/studies", tags=["studies"])


@router.get("")
def api_list_studies(module: Optional[str] = None, limit: int = 100):
    return {"studies": list_studies(limit=limit, module=module)}


@router.get("/{study_id}")
def api_get_study(study_id: str):
    study = get_study(study_id)
    if not study:
        raise HTTPException(status_code=404, detail="Study not found.")
    return study


@router.delete("/{study_id}")
def api_delete_study(study_id: str):
    ok = delete_study(study_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Study not found.")
    study_dir = UPLOADS_DIR / study_id
    if study_dir.exists():
        shutil.rmtree(study_dir, ignore_errors=True)
    return {"deleted": True, "id": study_id}


@router.get("/{study_id}/report.pdf")
def api_study_report_pdf(study_id: str):
    study = get_study(study_id)
    if not study:
        raise HTTPException(status_code=404, detail="Study not found.")
    pdf_bytes = generate_study_pdf(study)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="R-SCAN-AI-{study_id}.pdf"',
            "Cache-Control": "no-store",
        },
    )
