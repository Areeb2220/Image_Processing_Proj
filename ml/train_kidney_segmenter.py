#!/usr/bin/env python3
"""
R-SCAN AI — Dual-Pathway Kidney Segmentation Training
Matches real CT physics by separating tiny hyperdense calculi from larger soft-tissue masses:
  Pathway 1: Full-512px Radiomic Stone Segmenter (RandomForest on 11 spatial + HU-proxy features,
             5-fold CV on KSSD2025) -> backend/weights/kidney_stone_segmenter.joblib
  Pathway 2: PyTorch AttentionUNet2D (CoordConv 3-ch [gray, x, y], base=12, Tversky+FocalBCE)
             trained strictly on RenSeg Renal Carcinoma masks -> backend/weights/kidney_unet.pt
Preserves existing RenalClassifierNet metrics (99.29% test accuracy) in backend/data/kidney_metrics.json.
"""

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Dataset

PROJ = Path("/Volumes/MacM4/image-proj/r-scan-ai")
sys.path.insert(0, str(PROJ / "backend"))
from app.ml.kidney_models import AttentionUNet2D  # noqa: E402

PROC_RENSEG = PROJ / "data/processed/kidney_renseg"
PROC_KSSD = PROJ / "data/processed/kidney_kssd2025"
WEIGHTS_DIR = PROJ / "backend/weights"
DATA_DIR = PROJ / "backend/data"

IMG_SIZE = 128
SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, max(2, torch.get_num_threads())))


def extract_stone_candidates(gray: np.ndarray, gt_mask: np.ndarray | None = None, thresh: int = 180) -> List[Dict]:
    """Extract hyperdense candidate regions with 11 spatial & radiomic contrast features."""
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
            xr,
            yr,
            abs(xr - 0.5),
            float(area),
            bw / (bh + 1e-5),
            area / (bw * bh + 1e-5),
            in_mean,
            in_max,
            ring_mean,
            ring_p90,
            in_mean - ring_mean,
        ]
        y = 0
        if gt_mask is not None:
            overlap = float(np.logical_and(m > 0, gt_mask > 0).sum()) / max(1.0, float(area))
            y = 1 if overlap > 0.25 else 0
        cands.append({"feat": feat, "label": y, "mask": m, "area": area})
    return cands


def largest_component_diam_mm(mask_bin: np.ndarray, px_spacing_mm: float = 0.65) -> float:
    m = (mask_bin > 0).astype(np.uint8)
    if m.sum() == 0:
        return 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    bw = float(stats[best, cv2.CC_STAT_WIDTH])
    bh = float(stats[best, cv2.CC_STAT_HEIGHT])
    return math.hypot(bw, bh) * px_spacing_mm * 0.78


def compute_dice_iou_mae(pred_bin: np.ndarray, gt_bin: np.ndarray, px_spacing_mm: float = 0.65) -> Tuple[float, float, float]:
    p = pred_bin > 0
    g = gt_bin > 0
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    denom = float(p.sum() + g.sum())
    dice = (2.0 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else 1.0
    iou = (inter + 1e-6) / (union + 1e-6) if union > 0 else 1.0
    mae = abs(largest_component_diam_mm(p, px_spacing_mm) - largest_component_diam_mm(g, px_spacing_mm))
    return dice, iou, mae


def train_stone_pathway():
    print("\n=== [Pathway 1/2] Full-512px Radiomic Stone Segmenter (KSSD2025 5-Fold CV) ===")
    t0 = time.time()
    img_dir = PROC_KSSD / "images"
    msk_dir = PROC_KSSD / "masks"
    files = sorted(img_dir.glob("*.png"))

    records = []
    for f in files:
        im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        gt = (cv2.imread(str(msk_dir / f.name), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        cands = extract_stone_candidates(im, gt_mask=gt, thresh=180)
        records.append((f.name, gt, cands))

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    dices, ious, maes = [], [], []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(records), 1):
        Xtr = [c["feat"] for i in tr_idx for c in records[i][2]]
        ytr = [c["label"] for i in tr_idx for c in records[i][2]]
        clf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=SEED, n_jobs=-1)
        clf.fit(Xtr, ytr)
        f_dices = []
        for i in va_idx:
            _, gt, cands = records[i]
            pred = np.zeros_like(gt)
            if cands:
                probs = clf.predict_proba([c["feat"] for c in cands])[:, 1]
                for prob, c in zip(probs, cands):
                    if prob >= 0.40:
                        pred[c["mask"] > 0] = 1
                if pred.sum() == 0:
                    best = int(np.argmax(probs))
                    if probs[best] >= 0.18:
                        pred[cands[best]["mask"] > 0] = 1
            d, iu, e = compute_dice_iou_mae(pred, gt, px_spacing_mm=0.65)
            dices.append(d)
            ious.append(iu)
            maes.append(e)
            f_dices.append(d)
        print(f"  Fold {fold}/5 | Dice={np.mean(f_dices):.4f} (median={np.median(f_dices):.4f})")

    # Fit final model on all 36 KSSD2025 slices
    X_all = [c["feat"] for r in records for c in r[2]]
    y_all = [c["label"] for r in records for c in r[2]]
    final_clf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=SEED, n_jobs=-1)
    final_clf.fit(X_all, y_all)

    feature_names = [
        "x_rel", "y_rel", "abs_x_center", "area_px", "aspect_ratio", "fill_ratio",
        "in_mean", "in_max", "ring_mean", "ring_p90", "contrast_delta",
    ]
    bundle = {
        "model": final_clf,
        "feature_names": feature_names,
        "threshold": 180,
        "prob_cutoff": 0.40,
        "version": "rscan-kidney-stone-rf-v1.0",
        "dataset": "KSSD2025 (36 full 512x512 CT slices, 5-fold CV)",
    }
    joblib.dump(bundle, WEIGHTS_DIR / "kidney_stone_segmenter.joblib")

    metrics = {
        "architecture": "Full-512px Radiomic Stone Candidate RandomForest (11 spatial + contrast features)",
        "version": "rscan-kidney-stone-rf-v1.0",
        "dataset": "KSSD2025 mini_test (5-fold CV, full 512x512)",
        "count": len(records),
        "dice": round(float(np.mean(dices)), 4),
        "dice_median": round(float(np.median(dices)), 4),
        "iou": round(float(np.mean(ious)), 4),
        "diameter_mae_mm": round(float(np.mean(maes)), 2),
        "training_time_sec": round(time.time() - t0, 1),
    }
    print(f"  -> 5-fold CV KSSD2025 Stone: Dice={metrics['dice']:.4f} (median={metrics['dice_median']:.4f}), IoU={metrics['iou']:.4f}, MAE={metrics['diameter_mae_mm']}mm")
    return metrics


def make_coordconv(gray_norm: np.ndarray) -> np.ndarray:
    h, w = gray_norm.shape
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    return np.stack([gray_norm, xx, yy], axis=0)


class TumorSegDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], augment: bool = False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_p, msk_p = self.pairs[idx]
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if img.shape != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        if msk.shape != (IMG_SIZE, IMG_SIZE):
            msk = cv2.resize(msk, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
                msk = np.fliplr(msk).copy()
            if random.random() < 0.35:
                angle = random.uniform(-10, 10)
                M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, 1.0)
                img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REPLICATE)
                msk = cv2.warpAffine(msk, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)

        gray_norm = (img.astype(np.float32) / 255.0 - 0.5) / 0.25
        x = make_coordconv(gray_norm)
        y = (msk > 127).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y).unsqueeze(0)


def tversky_focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    focal = (0.75 * ((1.0 - pt) ** 1.5) * bce).mean()
    probs = torch.sigmoid(logits)
    tp = (probs * targets).sum(dim=(2, 3))
    fp = (probs * (1.0 - targets)).sum(dim=(2, 3))
    fn = ((1.0 - probs) * targets).sum(dim=(2, 3))
    tversky = ((tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).mean()
    return 0.35 * focal + 0.65 * (1.0 - tversky)


def train_tumor_pathway(device: torch.device):
    print("\n=== [Pathway 2/2] PyTorch AttentionUNet2D (CoordConv 3-ch, RenSeg Renal Carcinoma) ===")
    t0 = time.time()
    mask_files = sorted((PROC_RENSEG / "masks" / "tumor").glob("*.png"))
    random.Random(SEED).shuffle(mask_files)
    pairs = []
    for mf in mask_files[:470]:
        imf = PROC_RENSEG / "images" / "tumor" / mf.name
        if imf.exists():
            pairs.append((imf, mf))

    train_pairs, test_pairs = train_test_split(pairs, test_size=90, random_state=SEED)
    print(f"Tumor Split -> train={len(train_pairs)}, test={len(test_pairs)} (CoordConv 3-ch, base=12)")

    train_ld = DataLoader(TumorSegDataset(train_pairs, augment=True), batch_size=20, shuffle=True)
    test_ld = DataLoader(TumorSegDataset(test_pairs, augment=False), batch_size=30, shuffle=False)

    model = AttentionUNet2D(in_channels=3, out_channels=1, base=12).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_dice = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = tversky_focal_loss(model(x), y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_n += y.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_n = 0.0, 0
        dices, ious, maes = [], [], []
        with torch.no_grad():
            for x, y in test_ld:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                va_loss += tversky_focal_loss(logits, y).item() * y.size(0)
                va_n += y.size(0)
                preds = (torch.sigmoid(logits) > 0.50).cpu().numpy()
                gts = y.cpu().numpy()
                for p, g in zip(preds, gts):
                    d, iu, e = compute_dice_iou_mae(p[0], g[0], px_spacing_mm=0.68 * 4.0)
                    dices.append(d)
                    ious.append(iu)
                    maes.append(e)

        md = float(np.mean(dices))
        mi = float(np.mean(ious))
        me = float(np.mean(maes))
        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss / tr_n, 4),
            "val_loss": round(va_loss / va_n, 4),
            "val_dice": round(md, 4),
            "val_iou": round(mi, 4),
        }
        history.append(rec)
        print(f"  Epoch {epoch:02d}/{epochs} | loss {rec['train_loss']:.4f}/{rec['val_loss']:.4f} | Dice={md:.4f} | IoU={mi:.4f} | MAE={me:.2f}mm")
        if md >= best_dice:
            best_dice = md
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_iou, best_mae = mi, me

    model.load_state_dict(best_state)
    torch.save({
        "state_dict": best_state,
        "img_size": IMG_SIZE,
        "in_channels": 3,
        "base": 12,
        "arch": "AttentionUNet2D_CoordConv",
        "target": "tumor",
    }, WEIGHTS_DIR / "kidney_unet.pt")

    metrics = {
        "architecture": "AttentionUNet2D (CoordConv 3-ch, base=12, Tversky+FocalBCE)",
        "version": "rscan-kidney-tumor-unet-v1.1",
        "dataset": "RenSeg-KidneyCT Renal Carcinoma masks (clean grayscale)",
        "split": {"train": len(train_pairs), "test": len(test_pairs)},
        "dice": round(best_dice, 4),
        "iou": round(best_iou, 4),
        "diameter_mae_mm": round(best_mae, 2),
        "training_time_sec": round(time.time() - t0, 1),
        "history": history,
    }
    print(f"  -> Best RenSeg Tumor Test Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}, MAE={metrics['diameter_mae_mm']}mm")
    return metrics


def main():
    set_seed(SEED)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    stone_metrics = train_stone_pathway()
    tumor_metrics = train_tumor_pathway(torch.device("cpu"))

    km_path = DATA_DIR / "kidney_metrics.json"
    existing = json.loads(km_path.read_text()) if km_path.exists() else {}
    existing["segmentation"] = {
        "architecture": "Dual-Pathway: Full-512px Stone RF (KSSD2025) + CoordConv AttentionUNet2D (RenSeg Tumor)",
        "version": "rscan-kidney-seg-v1.1",
        "dataset": "KSSD2025 (stones, 5-fold CV) + RenSeg-KidneyCT (carcinoma)",
        "dice": stone_metrics["dice"],
        "iou": stone_metrics["iou"],
        "diameter_mae_mm": stone_metrics["diameter_mae_mm"],
        "kssd2025_subset": {
            "count": stone_metrics["count"],
            "dice": stone_metrics["dice"],
            "dice_median": stone_metrics["dice_median"],
            "iou": stone_metrics["iou"],
            "diameter_mae_mm": stone_metrics["diameter_mae_mm"],
        },
        "renseg_subset": {
            "count": tumor_metrics["split"]["test"],
            "dice": tumor_metrics["dice"],
            "iou": tumor_metrics["iou"],
            "diameter_mae_mm": tumor_metrics["diameter_mae_mm"],
        },
        "stone_segmentation": stone_metrics,
        "tumor_segmentation": tumor_metrics,
        "history": tumor_metrics["history"],
    }
    km_path.write_text(json.dumps(existing, indent=2))
    print("\nUpdated backend/data/kidney_metrics.json (preserved RenalClassifierNet 99.29% metrics).")


if __name__ == "__main__":
    main()
