"""Dashboard & Samples API Routes"""

import json
from typing import Any, Dict, List

from fastapi import APIRouter

from app.config import DATA_DIR
from app.database import list_studies
from app.ml.kidney_pipeline import KidneyPipeline
from app.ml.spine_pipeline import SpinePipeline

router = APIRouter(prefix="/api", tags=["dashboard"])


def _load_json(name: str, default: Any = None):
    p = DATA_DIR / name
    if p.exists():
        return json.loads(p.read_text())
    return default if default is not None else {}


@router.get("/samples")
def get_samples() -> Dict[str, List[Dict[str, Any]]]:
    kidney = _load_json("kidney_samples.json", [])
    spine = _load_json("spine_samples.json", [])
    return {"kidney": kidney, "spine": spine}


@router.get("/dashboard/summary")
def get_dashboard_summary() -> Dict[str, Any]:
    studies = list_studies(limit=200)
    kidney_studies = [s for s in studies if s["module"] == "kidney"]
    spine_studies = [s for s in studies if s["module"] == "spine"]
    severe_count = sum(1 for s in studies if s["severity"] == "severe")
    moderate_count = sum(1 for s in studies if s["severity"] == "moderate")
    mild_count = sum(1 for s in studies if s["severity"] == "mild")
    normal_count = sum(1 for s in studies if s["severity"] == "normal")

    eval_data = _load_json("evaluation_metrics.json", {})
    spider = _load_json("spider_cohort_summary.json", {})
    k_metrics = eval_data.get("kidney_pipeline", {})
    s_metrics = eval_data.get("spine_pipeline", {})

    return {
        "totals": {
            "total_scans": len(studies),
            "kidney_scans": len(kidney_studies),
            "spine_scans": len(spine_studies),
            "flagged_findings": severe_count + moderate_count,
            "severe_findings": severe_count,
        },
        "severity_distribution": [
            {"name": "Normal", "count": normal_count, "color": "#10B981"},
            {"name": "Mild", "count": mild_count, "color": "#38BDF8"},
            {"name": "Moderate", "count": moderate_count, "color": "#F59E0B"},
            {"name": "Severe", "count": severe_count, "color": "#F43F5E"},
        ],
        "module_distribution": [
            {"name": "Kidney CT", "count": len(kidney_studies), "color": "#06B6D4"},
            {"name": "Spine MRI", "count": len(spine_studies), "color": "#38BDF8"},
        ],
        "models": {
            "kidney": {
                "status": "ready" if k_metrics else "pending",
                "classifier_arch": k_metrics.get("classifier", {}).get("architecture", "RenalClassifierNet"),
                "classifier_accuracy": k_metrics.get("classifier", {}).get("accuracy"),
                "classifier_f1": k_metrics.get("classifier", {}).get("f1_macro"),
                "segmenter_arch": k_metrics.get("segmentation", {}).get("architecture", "AttentionUNet2D"),
                "segmenter_dice": k_metrics.get("segmentation", {}).get("dice"),
                "segmenter_iou": k_metrics.get("segmentation", {}).get("iou"),
                "version": k_metrics.get("classifier", {}).get("version", "rscan-kidney-cls-v1.0"),
            },
            "spine": {
                "status": "ready" if s_metrics else "pending",
                "grader_arch": s_metrics.get("architecture", "SPIDER Random Forest Ensemble"),
                "lee_kappa": s_metrics.get("tasks", {}).get("lee_stenosis", {}).get("cohen_weighted_kappa"),
                "herniation_auc": s_metrics.get("tasks", {}).get("herniation", {}).get("roc_auc"),
                "pfirrmann_kappa": s_metrics.get("tasks", {}).get("pfirrmann", {}).get("cohen_weighted_kappa"),
                "cohort_patients": spider.get("num_patients", 218),
                "cohort_discs": spider.get("num_discs", 1520),
                "version": s_metrics.get("version", "rscan-spine-grader-v1.0"),
            },
        },
        "recent_studies": studies[:12],
    }
