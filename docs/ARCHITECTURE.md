# R-SCAN AI — System Architecture

## Overview
R-SCAN AI unifies **two strictly separated medical imaging AI pipelines** behind a single hospital-grade PACS web workstation and clinical PDF reporting engine.

```
┌──────────────────────────────────────────────────────────────────────┐
│                   Next.js 16 ("Diagnostic Slate")                    │
│  Dashboard (/)  ·  PACS Viewer (/viewer)  ·  Reports (/reports)      │
│  Evaluation & Research Benchmarks (/evaluation)                      │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ REST / Multipart / Static / PDF
┌──────────────────────────────▼───────────────────────────────────────┐
│                         FastAPI AI Backend                           │
│  DICOM (pydicom + HU)  ·  NIfTI (nibabel + slices)  ·  PNG/JPG       │
├─────────────────────────────────┬────────────────────────────────────┤
│   Module 1: Kidney CT Pipeline  │   Module 2: Spine MRI Pipeline     │
│  • RenalClassifierNet (PyTorch) │  • Lumbar ROI + CSF Canal Tracer   │
│  • AttentionUNet2D (PyTorch)    │  • Disc Level Localizer (L1–S1)    │
│  • Connected-region laterality  │  • Morphometric Feature Extractor  │
│  • Diameter (mm) & Area (mm²)   │  • SPIDER Calibrated Multi-Output  │
│  • Live GT Dice/IoU/MAE check   │    Grader (Pfirrmann/Lee/Pathology)│
├─────────────────────────────────┴────────────────────────────────────┤
│   SQLite Study Store (Postgres-ready)  ·  ReportLab PDF Generator    │
└──────────────────────────────────────────────────────────────────────┘
```

## Critical Data Integrity Safeguards
1. **Zero Color-Channel Leakage (`RenSeg-KidneyCT`)**: Raw annotated JPGs bake red lesion outlines into the RGB channels. `ml/prepare_datasets.py` extracts the binary segmentation mask first, then reconstructs a pure grayscale CT slice from `min(G, B)` + contour-stroke Telea inpainting so `max|R - G| == 0`.
2. **Zero Patient Leakage (`SPIDER`)**: `ml/train_spine_models.py` splits strictly on `Patient` using `overview.csv`'s official `training` (175 patients) vs `validation` (43 patients) partition—never random row splits across discs of the same patient.
3. **Clear Calibration & Non-Diagnostic Disclaimers**: All mm measurements indicate calibrated pixel spacing source (`DICOM Header`, `NIfTI Affine`, or `User/Estimated Fallback`). Every UI result panel and PDF report prominently states that R-SCAN AI is a research/decision-support prototype and not a standalone clinical diagnosis.

## Local vs GPU Colab Training
- **Local CPU Training (`ml/`)**: Genuine trained PyTorch (`kidney_classifier.pt`, `kidney_unet.pt`) and scikit-learn (`spine_grader.joblib`) weights running fast offline on Apple Silicon CPU.
- **Google Colab GPU Training (`notebooks/RSCAN_AI_Complete_Training_Colab.ipynb`)**: Full-resolution `EfficientNet-B0` (4-class Kaggle CT Kidney incl. Cyst), `U-Net++ (ResNet34)` (KSSD2025 + RenSeg), `MONAI UNet` (SPIDER vertebrae/discs/canal), and `ResNet34/ConvNeXt` (RSNA 2024 LumbarDISC stenosis grading).
