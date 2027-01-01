#!/usr/bin/env python3
"""
R-SCAN AI — Unified Evaluation Aggregator
Consolidates real held-out test metrics from local Kidney & Spine training runs,
KSSD2025 FlexUNet benchmark curves, SPIDER cohort summary, 4-paper literature benchmarks,
and dataset registry into backend/data/evaluation_metrics.json.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path("/Volumes/MacM4/image-proj/r-scan-ai/backend/data")


def load_json(name: str):
    p = DATA_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    kidney = load_json("kidney_metrics.json")
    spine = load_json("spine_metrics.json")
    kssd = load_json("kssd2025_benchmark.json")
    spider = load_json("spider_cohort_summary.json")
    lit = load_json("literature_benchmarks.json")
    reg = load_json("dataset_registry.json")

    unified = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system_name": "R-SCAN AI",
        "kidney_pipeline": kidney,
        "spine_pipeline": spine,
        "kssd2025_reference": kssd,
        "spider_cohort": spider,
        "literature_benchmarks": lit.get("papers", []),
        "dataset_registry": reg.get("datasets", []),
        "model_status": {
            "kidney_classifier": {
                "loaded_file": "backend/weights/kidney_classifier.pt",
                "version": kidney.get("classifier", {}).get("version", "rscan-kidney-cls-v1.0"),
                "metric_summary": f"Acc {kidney.get('classifier', {}).get('accuracy', 0)*100:.1f}% · F1 {kidney.get('classifier', {}).get('f1_macro', 0)*100:.1f}%",
            },
            "kidney_segmenter": {
                "loaded_file": "backend/weights/kidney_unet.pt",
                "version": kidney.get("segmentation", {}).get("version", "rscan-kidney-seg-v1.0"),
                "metric_summary": f"Dice {kidney.get('segmentation', {}).get('dice', 0)*100:.1f}% · IoU {kidney.get('segmentation', {}).get('iou', 0)*100:.1f}%",
            },
            "spine_grader": {
                "loaded_file": "backend/weights/spine_grader.joblib",
                "version": spine.get("version", "rscan-spine-grader-v1.0"),
                "metric_summary": f"Lee κw {spine.get('tasks', {}).get('lee_stenosis', {}).get('cohen_weighted_kappa', 0):.2f} · Herniation AUC {spine.get('tasks', {}).get('herniation', {}).get('roc_auc', 0):.2f}",
            },
        },
    }
    out_path = DATA_DIR / "evaluation_metrics.json"
    out_path.write_text(json.dumps(unified, indent=2))
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print("Model Status Summary:", json.dumps(unified["model_status"], indent=2))


if __name__ == "__main__":
    main()
