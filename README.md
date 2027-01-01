# R-SCAN AI — AI-Powered Renal & Spinal Imaging Intelligence System

Full-stack, dual-pipeline medical imaging workstation combining **Kidney CT** (stone & renal carcinoma detection/segmentation) and **Lumbar Spine MRI** (disc level localization, Pfirrmann grading, herniation/bulging detection, and Lee central canal stenosis scoring) with an interactive PACS viewer and downloadable clinical PDF reports.

> **Disclaimer:** R-SCAN AI is an academic research & clinical decision-support prototype. Outputs are **not** standalone clinical diagnoses.

## Quick Start

```bash
cd /Volumes/MacM4/image-proj/r-scan-ai
chmod +x start.sh
./start.sh
```

- **Frontend Workstation:** http://127.0.0.1:3000
- **FastAPI Backend & Docs:** http://127.0.0.1:8000/docs

## Architecture & Key Folders

- `backend/` — FastAPI server, SQLite study store (Postgres-ready), DICOM/NIfTI I/O (`pydicom`, `nibabel`), separate Kidney & Spine inference pipelines, and ReportLab PDF generator.
- `frontend/` — Next.js 15 App Router workstation (**Diagnostic Slate** UI) with Dashboard (`/`), Interactive PACS Scan Viewer (`/viewer`), Clinical Reports (`/reports`), and Evaluation & Research Benchmarks (`/evaluation`).
- `ml/` — Reproducible dataset preparation (`prepare_datasets.py`), Kidney classifier & Dual-Pathway segmentation training (`train_kidney_models.py`, `train_kidney_segmenter.py`), SPIDER Spine grading training (`train_spine_models.py`), and evaluation aggregator (`evaluate_all.py`).
- `notebooks/RSCAN_AI_Complete_Training_Colab.ipynb` — Complete GPU training notebook for Google Colab (Kaggle `ct-kidney-dataset` 4-class EfficientNet-B0, `U-Net++ ResNet34`, `MONAI UNet`, and `RSNA 2024 Lumbar Spine` ConvNeXt-Tiny).
- `docs/` — `ARCHITECTURE.md` and `RESEARCH_SYNTHESIS.md` summarizing all 4 supplied research papers.

## Real Local Validation Metrics

| Pipeline | Model | Validation Result |
|---|---|---|
| Kidney CT Classification | `RenalClassifierNet` (clean grayscale RenSeg) | **99.29%** Test Accuracy · **99.29%** F1 |
| Kidney Stone Segmentation | Full-512px Radiomic RF (KSSD2025 5-fold CV) | **85.91%** Mean Dice (**94.65%** Median) · **0.78 mm** MAE |
| Kidney Tumor Segmentation | `AttentionUNet2D` CoordConv (RenSeg) | **68.19%** Test Dice · **56.01%** IoU |
| Spine MRI Grading | SPIDER Multi-Output RF (0 patient overlap) | Lee `κw = 0.94` · Herniation `AUC = 0.982` · Pfirrmann `κw = 0.94` |
