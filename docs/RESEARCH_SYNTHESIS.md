# R-SCAN AI — Research Literature Synthesis

This document synthesizes the four peer-reviewed papers provided in the project workspace and explains how each directly informed the R-SCAN AI architecture, loss functions, preprocessing safeguards, and evaluation metrics.

## 1. KSSD2025 (Kidney Stone Segmentation)
- **Source**: Bouzon et al., *IEEE Access*, Vol. 13, 2025 — DOI: `10.1109/ACCESS.2025.3610027`
- **Dataset**: 838 manually annotated axial non-contrast CT images + 17 external hospital test cases (right kidney, left kidney, ureter) + healthy negative controls.
- **5-Fold Cross-Validation Benchmarks (Table 3)**:
  - **Modified U-Net**: Dice `97.06 ± 0.39%`, Jaccard/IoU `94.65 ± 0.62%`, Precision `97.83 ± 0.33%`, Recall `96.61 ± 0.77%` (`1.39M` params)
  - **Modified U-Net++**: Dice `96.63 ± 0.63%`, IoU `93.97 ± 0.83%`
  - **Modified U-Net3+**: Dice `96.68 ± 0.61%`, IoU `94.02 ± 0.86%`
  - **TransU-Net**: Dice `95.53 ± 0.89%`, IoU `92.21 ± 1.27%` (`4.51M` params)
- **External Generalization (Table 5)**: U-Net3+ achieved the highest external average Dice (`86.78%`, ureter `91.99%`) vs U-Net (`75.44%`), highlighting the need for external-dataset validation and multi-scale attention for tiny, low-contrast calculi.
- **Design Impact in R-SCAN AI**: We combine Attention Gates into our local `AttentionUNet2D` trained with **BCE + Soft Dice Loss**, extract exact connected stone contours for mm diameter estimation, and compute live Dice/IoU against KSSD2025 ground truth inside the PACS viewer.

## 2. Lumbar Central Canal Stenosis (LCCS) on Sagittal MRI
- **Source**: van der Graaf et al., *European Radiology*, 2025 (35:2298–2306) — DOI: `10.1007/s00330-024-11080-0`
- **Cohort**: 186 patients, 683 intervertebral disc levels graded using the 4-class Lee system (0–3).
- **Key Findings**: Random Forest models trained on **absolute + relative morphometric features** (dural sac CSA, AP diameter, FSL, normalized against cranially adjacent mid-vertebral reference) achieved:
  - Multiclass Cohen's Weighted Kappa: **`0.86`** (95% CI: `0.82–0.90`), matching/exceeding radiologist readers R3 (`0.85`) and R4 (`0.73`).
  - Binary Stenosis AUC (0–1 vs 2–3): **`0.98`** (95% CI: `0.97–0.99`), Sensitivity **`93%`**, Specificity **`91%`**, Accuracy **`93%`**.
- **Design Impact in R-SCAN AI**: Our Spine MRI pipeline uses anatomical morphometric extraction (disc height, height ratio, T2 hydration signal, posterior protrusion index, AP spinal canal diameter & narrowing ratio) coupled with a patient-wise Random Forest / HistGradientBoosting ensemble calibrated on SPIDER (`radiological_gradings.csv`) to predict Pfirrmann, herniation, bulging, narrowing, Modic, spondylolisthesis, and Lee stenosis grades.

## 3. Automated Detection, Labelling & Grading of Clinical Spinal MRIs (CAST / Genodisc)
- **Source**: Windsor, Jamaludin, Kadir & Zisserman, *Scientific Reports (Nature)*, 2024 (14:14993) — DOI: `10.1038/s41598-024-64580-w`
- **Key Findings**:
  - Vertebra detection/labeling on Genodisc lumbar MRIs (421 scans, 2,947 vertebrae): Precision **`99.7%`**, Recall **`99.7%`**, IDR **`98.4%`**, Localization Error **`1.6 ± 1.1 mm`**.
  - Context-Aware Spinal Transformer (CAST) combining **T1w + T2w** improved average balanced accuracy from `85.8%` (SpineNet T2w) to **`87.4%`**, with T2w providing the dominant signal for Pfirrmann disc hydration grading (`71.7%` vs `64.5%` T1w-only).
- **Design Impact in R-SCAN AI**: Our Spine pipeline defaults to sagittal T2w for hydration/CSF canal profiling, labels L1–L2 through L5–S1 levels sequentially, and exposes T1w+T2w multi-sequence fusion inside the Google Colab GPU training notebook.

## 4. TRUSTED — Paired 3D Ultrasound + CT Kidney Dataset
- **Source**: Ndzimbong et al., *Scientific Data (Nature)*, 2025 (12:615) — DOI: `10.1038/s41597-025-04467-1`
- **Cohort**: 48 patients (96 kidneys), paired 3D transabdominal US and CT with STAPLE consensus segmentations.
- **Key Findings**: CT kidney segmentation Dice **`79.63–90.09%`** vs US **`70.51–80.70%`**; best practical registration (BCPD affine with nnU-Net surfaces) achieved TRE **`4.47 mm`** and Dice **`84.10%`**.
- **Design Impact in R-SCAN AI**: Informs our Phase-1 CT-first deployment decision and Phase-2 roadmap for adding ultrasound modality support and CT-US fusion.

## Auxiliary Zenodo Metadata Cataloged
- `10999754.json`: **PANORAMA Challenge** (2,238 contrast-enhanced abdominal CT scans) — multi-organ CT reference.
- `11199559.json`: **HNTSMRG 2024 Challenge** (MR-guided tumor segmentation) — MR segmentation protocol reference.
