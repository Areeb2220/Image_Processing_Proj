"""Evaluation, Research Benchmarks & Dataset Registry Routes"""

import json
from fastapi import APIRouter
from app.config import DATA_DIR

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/metrics")
def get_evaluation_metrics():
    p = DATA_DIR / "evaluation_metrics.json"
    if p.exists():
        return json.loads(p.read_text())
    return {
        "kidney_pipeline": {},
        "spine_pipeline": {},
        "kssd2025_reference": {},
        "spider_cohort": {},
        "literature_benchmarks": [],
        "dataset_registry": [],
    }
