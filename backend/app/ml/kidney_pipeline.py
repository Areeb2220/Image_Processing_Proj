"""
R-SCAN AI — Dual-Pathway Kidney CT Inference & Measurement Pipeline
Loads separate trained models:
  1. RenalClassifierNet (PyTorch, 99.29% test acc on clean grayscale RenSeg-KidneyCT)
  2. Full-512px Radiomic Stone Segmenter (RandomForest, 5-fold CV on KSSD2025)
  3. CoordConv AttentionUNet2D (PyTorch 3-ch [gray, x, y] for Renal Carcinoma masses)
Produces RGBA overlay PNG, binary mask PNG, connected-region laterality,
calibrated largest-component max diameter (mm), area (mm²), HU estimate,
and live Dice / IoU / Diameter MAE when ground-truth mask is present.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np
import torch

from app.config import WEIGHTS_DIR
from app.ml.kidney_models import AttentionUNet2D, RenalClassifierNet

CLASSES = ["Normal", "Stone", "Tumor"]


def _make_coordconv(gray_norm: np.ndarray) -> np.ndarray:
    h, w = gray_norm.shape
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([gray_norm, xx, yy], axis=0)


def _extract_stone_candidates(gray: np.ndarray, thresh: int = 180) -> List[Dict[str, Any]]:
    h, w = gray.shape[:2]
    cand_bin = (gray >= thresh).astype(np.uint8)
    n, lbls, stats, cents = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    cands = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4 or area > 3500:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        m = (lbls == i).astype(np.uint8)
        dil = cv2.dilate(m, np.ones((15, 15), np.uint8)) - cv2.dilate(m, np.ones((5, 5), np.uint8))
        ring_vals = gray[dil > 0]
        ring_mean = float(ring_vals.mean()) if ring_vals.size > 0 else 0.0
        ring_p90 = float(np.percentile(ring_vals, 90)) if ring_vals.size > 0 else 0.0
        in_vals = gray[m > 0]
        in_mean = float(in_vals.mean())
        in_max = float(in_vals.max())
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        xr, yr = cx / max(1.0, w), cy / max(1.0, h)
        feat = [
            xr, yr, abs(xr - 0.5), float(area),
            bw / (bh + 1e-5), area / (bw * bh + 1e-5),
            in_mean, in_max, ring_mean, ring_p90, in_mean - ring_mean,
        ]
        cands.append({"feat": feat, "mask": m, "area": area})
    return cands


class KidneyPipeline:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cls_model: Optional[RenalClassifierNet] = None
        self.stone_bundle: Optional[Dict[str, Any]] = None
        self.seg_model: Optional[AttentionUNet2D] = None
        self.seg_in_channels = 3
        self.cls_version = "rscan-kidney-cls-v1.0"
        self.seg_version = "rscan-kidney-seg-v1.1"
        self.img_size = 128
        self.ready = False
        self.load()

    def load(self) -> None:
        cls_path = WEIGHTS_DIR / "kidney_classifier.pt"
        stone_path = WEIGHTS_DIR / "kidney_stone_segmenter.joblib"
        seg_path = WEIGHTS_DIR / "kidney_unet.pt"

        if cls_path.exists():
            ckpt = torch.load(str(cls_path), map_location=self.device, weights_only=False)
            classes = ckpt.get("classes", CLASSES)
            self.img_size = int(ckpt.get("img_size", 128))
            m = RenalClassifierNet(num_classes=len(classes), in_channels=1).to(self.device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self.cls_model = m

        if stone_path.exists():
            self.stone_bundle = joblib.load(str(stone_path))

        if seg_path.exists():
            ckpt = torch.load(str(seg_path), map_location=self.device, weights_only=False)
            base = int(ckpt.get("base", 12))
            self.seg_in_channels = int(ckpt.get("in_channels", 3))
            m = AttentionUNet2D(in_channels=self.seg_in_channels, out_channels=1, base=base).to(self.device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            self.seg_model = m

        self.ready = self.cls_model is not None and (self.stone_bundle is not None or self.seg_model is not None)

    def _preprocess_cls(self, gray: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(gray, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.25
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(self.device)

    def _preprocess_seg(self, gray: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(gray, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.25
        if self.seg_in_channels == 3:
            tensor_np = _make_coordconv(arr)
            return torch.from_numpy(tensor_np).unsqueeze(0).to(self.device)
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(self.device)

    @staticmethod
    def _laterality(cx: float, width: int) -> str:
        rel = cx / max(1.0, float(width))
        if rel < 0.44:
            return "Right Kidney (Axial Left)"
        if rel > 0.56:
            return "Left Kidney (Axial Right)"
        return "Midline / Renal Pelvis"

    @staticmethod
    def _largest_component_diam(mask_bin: np.ndarray, px_mm: float) -> float:
        m = (mask_bin > 0).astype(np.uint8)
        if m.sum() == 0:
            return 0.0
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return 0.0
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bw = float(stats[best, cv2.CC_STAT_WIDTH])
        bh = float(stats[best, cv2.CC_STAT_HEIGHT])
        return math.hypot(bw, bh) * px_mm * 0.78

    @classmethod
    def _calc_gt_metrics(cls, pred_bin: np.ndarray, gt_bin: np.ndarray, px_mm: float) -> Dict[str, Any]:
        p = pred_bin > 0
        g = gt_bin > 0
        inter = float(np.logical_and(p, g).sum())
        union = float(np.logical_or(p, g).sum())
        denom = float(p.sum() + g.sum())
        dice = (2.0 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else 1.0
        iou = (inter + 1e-6) / (union + 1e-6) if union > 0 else 1.0
        d_pred = cls._largest_component_diam(p, px_mm)
        d_gt = cls._largest_component_diam(g, px_mm)
        return {
            "dice_score": round(dice, 4),
            "iou_score": round(iou, 4),
            "pred_diameter_mm": round(d_pred, 2),
            "gt_diameter_mm": round(d_gt, 2),
            "diameter_error_mm": round(abs(d_pred - d_gt), 2),
            "gt_area_px": int(g.sum()),
            "pred_area_px": int(p.sum()),
        }

    def _run_stone_pathway(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        h, w = gray.shape[:2]
        mask_bin = np.zeros((h, w), dtype=np.uint8)
        prob_map = np.zeros((h, w), dtype=np.float32)
        if not self.stone_bundle:
            return mask_bin, prob_map, 0.0

        thresh = int(self.stone_bundle.get("threshold", 180))
        cutoff = float(self.stone_bundle.get("prob_cutoff", 0.40))
        clf = self.stone_bundle["model"]
        cands = _extract_stone_candidates(gray, thresh=thresh)
        if not cands:
            return mask_bin, prob_map, 0.0

        probs = clf.predict_proba([c["feat"] for c in cands])[:, 1]
        max_prob = float(np.max(probs))
        for prob, c in zip(probs, cands):
            prob_map[c["mask"] > 0] = np.maximum(prob_map[c["mask"] > 0], float(prob))
            if prob >= cutoff:
                mask_bin[c["mask"] > 0] = 255
        return mask_bin, prob_map, max_prob

    def _render_overlay(
        self,
        gray: np.ndarray,
        mask_bin: np.ndarray,
        regions: List[Dict[str, Any]],
        pred_class: str,
    ) -> np.ndarray:
        h, w = gray.shape[:2]
        overlay = np.zeros((h, w, 4), dtype=np.uint8)
        if mask_bin.sum() == 0:
            return overlay

        fill_rgba = (244, 63, 94, 130) if pred_class == "Stone" else (245, 158, 11, 108)
        contour_rgba = (255, 92, 120, 255) if pred_class == "Stone" else (251, 191, 36, 255)

        overlay[mask_bin > 0] = fill_rgba
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, contour_rgba, thickness=2, lineType=cv2.LINE_AA)

        placed_labels: List[tuple[int, int, int, int]] = []
        for i, r in enumerate(regions[:4]):
            x1, y1, x2, y2 = r["bbox"]
            pad = 7
            bx1, by1 = max(2, x1 - pad), max(2, y1 - pad)
            bx2, by2 = min(w - 3, x2 + pad), min(h - 3, y2 + pad)
            tick = max(6, min(14, (bx2 - bx1) // 2))
            col = (6, 182, 212, 255)  # Renal Cyan
            for (px, py, dx, dy) in [
                (bx1, by1, tick, tick),
                (bx2, by1, -tick, tick),
                (bx1, by2, tick, -tick),
                (bx2, by2, -tick, -tick),
            ]:
                cv2.line(overlay, (px, py), (px + dx, py), col, 2, cv2.LINE_AA)
                cv2.line(overlay, (px, py), (px, py + dy), col, 2, cv2.LINE_AA)

            label = f"R{i+1}: {r['max_diameter_mm']:.1f} mm"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            tx = min(max(6, bx1), w - tw - 10)
            ty = max(18, by1 - 8)
            # Nudge label chip vertically if it overlaps a previously placed chip
            for _ in range(6):
                rect = (tx - 2, ty - th - 4, tx + tw + 4, ty + 3)
                hit = any(not (rect[2] < p[0] or rect[0] > p[2] or rect[3] < p[1] or rect[1] > p[3]) for p in placed_labels)
                if not hit:
                    break
                ty = ty - (th + 10) if ty - (th + 10) > 18 else by2 + th + 12
            placed_labels.append((tx - 2, ty - th - 4, tx + tw + 4, ty + 3))
            cv2.rectangle(overlay, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 3), (7, 11, 16, 232), -1)
            cv2.rectangle(overlay, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 3), col, 1)
            cv2.putText(overlay, label, (tx + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (241, 245, 249, 255), 1, cv2.LINE_AA)

        return overlay

    def analyze(
        self,
        gray_uint8: np.ndarray,
        study_dir: Path,
        pixel_spacing_mm: float = 0.65,
        hu_array: Optional[np.ndarray] = None,
        gt_mask_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        if not self.ready:
            self.load()
        h, w = gray_uint8.shape[:2]

        # 1. Classification (RenalClassifierNet)
        probs = [1.0 / 3, 1.0 / 3, 1.0 / 3]
        if self.cls_model is not None:
            with torch.no_grad():
                logits = self.cls_model(self._preprocess_cls(gray_uint8))
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy().tolist()

        cls_idx = int(np.argmax(probs))
        pred_class = CLASSES[cls_idx]
        confidence = float(probs[cls_idx])

        # 2. Pathway 1 — Full-512px Radiomic Stone Detection (KSSD2025 calibrated)
        stone_mask, stone_prob_map, stone_max_prob = self._run_stone_pathway(gray_uint8)
        active_pathway = "None"

        # If high-confidence hyperdense renal calculus is found on non-contrast CT, elevate detection to Stone
        if stone_max_prob >= 0.55 and stone_mask.sum() > 0:
            pred_class = "Stone"
            confidence = max(confidence, stone_max_prob)
            mask_bin = stone_mask
            prob_map = stone_prob_map
            active_pathway = "Radiomic Stone RF (Full-512px, KSSD2025)"
        elif pred_class == "Stone" and stone_mask.sum() > 0:
            mask_bin = stone_mask
            prob_map = stone_prob_map
            active_pathway = "Radiomic Stone RF (Full-512px, KSSD2025)"
        elif pred_class == "Tumor" and self.seg_model is not None:
            with torch.no_grad():
                seg_logits = self.seg_model(self._preprocess_seg(gray_uint8))
                seg_prob_small = torch.sigmoid(seg_logits)[0, 0].cpu().numpy()
                prob_map = cv2.resize(seg_prob_small, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_bin = (prob_map >= 0.50).astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, k)
            mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, k)
            active_pathway = "CoordConv AttentionUNet2D (RenSeg Tumor)"
        else:
            mask_bin = np.zeros((h, w), dtype=np.uint8)
            prob_map = stone_prob_map

        # Connected region extraction
        num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        regions: List[Dict[str, Any]] = []
        min_area = 4 if pred_class == "Stone" else max(40, int(h * w * 0.0002))
        for lbl in range(1, num_labels):
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_px < min_area:
                mask_bin[labels_im == lbl] = 0
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            reg_mask = labels_im == lbl
            max_diam_mm = math.hypot(bw, bh) * pixel_spacing_mm * 0.78
            area_mm2 = area_px * (pixel_spacing_mm ** 2)
            mean_intensity = float(gray_uint8[reg_mask].mean())
            mean_hu = float(hu_array[reg_mask].mean()) if hu_array is not None else round(mean_intensity * 3.8 - 180.0, 1)
            reg_conf = float(prob_map[reg_mask].mean())

            regions.append({
                "id": f"R{len(regions) + 1}",
                "laterality": self._laterality(cx, w),
                "max_diameter_mm": round(max_diam_mm, 2),
                "area_mm2": round(area_mm2, 2),
                "area_px": area_px,
                "bbox": [bx, by, bx + bw, by + bh],
                "centroid_px": [round(cx, 1), round(cy, 1)],
                "estimated_hu": round(mean_hu, 1),
                "confidence": round(min(0.99, reg_conf), 3),
            })

        regions.sort(key=lambda r: r["area_px"], reverse=True)

        if pred_class == "Normal" and len(regions) == 0:
            summary_label = "Normal Renal Parenchyma"
            severity = "normal"
            primary_location = "Bilateral — No focal calculus or mass"
        elif pred_class == "Stone":
            summary_label = f"Suspected Renal Calculus ({len(regions)} region{'s' if len(regions) != 1 else ''})" if regions else "Suspected Renal Calculus"
            max_d = regions[0]["max_diameter_mm"] if regions else 0.0
            severity = "severe" if max_d >= 10.0 else ("moderate" if max_d >= 5.0 else "mild")
            primary_location = regions[0]["laterality"] if regions else "Renal Collecting System"
        elif pred_class == "Tumor":
            summary_label = "Suspected Renal Mass / Carcinoma"
            severity = "severe"
            primary_location = regions[0]["laterality"] if regions else "Renal Cortex"
        else:
            summary_label = f"Focal Region Detected ({len(regions)})"
            severity = "mild"
            primary_location = regions[0]["laterality"] if regions else "Indeterminate"

        study_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(study_dir / "original.png"), gray_uint8)
        cv2.imwrite(str(study_dir / "mask.png"), mask_bin)
        overlay_rgba = self._render_overlay(gray_uint8, mask_bin, regions, pred_class)
        cv2.imwrite(str(study_dir / "overlay.png"), cv2.cvtColor(overlay_rgba, cv2.COLOR_RGBA2BGRA))

        gt_eval = None
        if gt_mask_path and gt_mask_path.exists():
            gt_raw = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            if gt_raw is not None:
                gt_resized = cv2.resize(gt_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                gt_eval = self._calc_gt_metrics(mask_bin, gt_resized, pixel_spacing_mm)

        findings = [
            {
                "label": pred_class,
                "title": summary_label,
                "location": primary_location,
                "confidence": round(confidence, 4),
                "severity": severity,
                "detail": (
                    f"Segmented via {active_pathway}. Verify largest-component diameter against DICOM pixel spacing."
                    if regions
                    else "No focal high-probability lesion mask exceeded segmentation threshold on this slice."
                ),
            }
        ]
        for r in regions[:5]:
            findings.append({
                "label": f"{r['id']} · {r['laterality']}",
                "title": f"{'Calculus' if pred_class == 'Stone' else 'Lesion'} Region {r['id']}",
                "location": r["laterality"],
                "confidence": r["confidence"],
                "severity": "severe" if r["max_diameter_mm"] >= 10 else ("moderate" if r["max_diameter_mm"] >= 5 else "mild"),
                "detail": f"Est. max diameter {r['max_diameter_mm']:.1f} mm · Area {r['area_mm2']:.1f} mm² · Mean est. {r['estimated_hu']:.0f} HU",
            })

        measurements = {
            "num_regions": len(regions),
            "max_diameter_mm": round(regions[0]["max_diameter_mm"], 2) if regions else 0.0,
            "total_area_mm2": round(sum(r["area_mm2"] for r in regions), 2),
            "primary_location": primary_location,
            "estimated_hu_primary": regions[0]["estimated_hu"] if regions else None,
            "pixel_spacing_mm": pixel_spacing_mm,
            "active_segmentation_pathway": active_pathway,
            "class_probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
            "regions": regions,
            "ground_truth_validation": gt_eval,
        }

        return {
            "summary_label": summary_label,
            "severity": severity,
            "confidence": round(confidence, 4),
            "findings": findings,
            "measurements": measurements,
            "model_version": f"{self.cls_version} + {self.seg_version}",
        }
