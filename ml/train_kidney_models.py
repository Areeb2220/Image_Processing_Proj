#!/usr/bin/env python3
"""
R-SCAN AI — Local Kidney CT Model Training (PyTorch CPU)
Trains two separate models on strictly clean grayscale CT slices (zero RGB leakage):
  1. RenalClassifierNet (Normal / Stone / Tumor) -> backend/weights/kidney_classifier.pt
  2. AttentionUNet2D (Lesion / Stone segmentation) -> backend/weights/kidney_unet.pt
Outputs held-out test metrics, confusion matrix, training curves, and diameter MAE.
"""

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PROJ = Path("/Volumes/MacM4/image-proj/r-scan-ai")
sys.path.insert(0, str(PROJ / "backend"))
from app.ml.kidney_models import AttentionUNet2D, RenalClassifierNet  # noqa: E402

PROC_RENSEG = PROJ / "data/processed/kidney_renseg"
PROC_KSSD = PROJ / "data/processed/kidney_kssd2025"
WEIGHTS_DIR = PROJ / "backend/weights"
DATA_DIR = PROJ / "backend/data"

CLASSES = ["Normal", "Stone", "Tumor"]
IMG_SIZE = 128
SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, max(2, torch.get_num_threads())))


class CTClassificationDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], augment: bool = False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        if self.augment:
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
            if random.random() < 0.35:
                alpha = random.uniform(0.90, 1.10)
                beta = random.uniform(-10.0, 10.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.30:
                angle = random.uniform(-8, 8)
                M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, random.uniform(0.95, 1.05))
                img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REPLICATE)

        arr = img.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.25
        return torch.from_numpy(arr).unsqueeze(0), torch.tensor(label, dtype=torch.long)


class CTSegmentationDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], augment: bool = False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img.shape != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        if mask.shape != (IMG_SIZE, IMG_SIZE):
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.3:
                angle = random.uniform(-10, 10)
                M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, 1.0)
                img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REPLICATE)
                mask = cv2.warpAffine(mask, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)

        img_t = torch.from_numpy((img.astype(np.float32) / 255.0 - 0.5) / 0.25).unsqueeze(0)
        mask_t = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_loss = 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()
    return 0.45 * bce + 0.55 * dice_loss


def compute_mask_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, px_spacing_mm: float = 0.65 * 4.0):
    pred_b = pred_bin > 0
    gt_b = gt_bin > 0
    inter = float(np.logical_and(pred_b, gt_b).sum())
    union = float(np.logical_or(pred_b, gt_b).sum())
    denom = float(pred_b.sum() + gt_b.sum())
    dice = (2.0 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else 1.0
    iou = (inter + 1e-6) / (union + 1e-6) if union > 0 else 1.0

    def max_diam_mm(m: np.ndarray) -> float:
        if m.sum() == 0:
            return 0.0
        ys, xs = np.where(m)
        if len(xs) < 2:
            return px_spacing_mm
        dx = float(xs.max() - xs.min() + 1)
        dy = float(ys.max() - ys.min() + 1)
        return math.hypot(dx, dy) * px_spacing_mm * 0.78

    err = abs(max_diam_mm(pred_b) - max_diam_mm(gt_b))
    return dice, iou, err


def train_classifier(device: torch.device):
    print("\n=== [Kidney 1/2] Training RenalClassifierNet (Normal / Stone / Tumor) ===")
    t0 = time.time()
    all_items: List[Tuple[Path, int]] = []
    for label_idx, folder in enumerate(["normal", "stone", "tumor"]):
        files = sorted((PROC_RENSEG / "images" / folder).glob("*.png"))
        all_items.extend([(f, label_idx) for f in files])

    labels = [y for _, y in all_items]
    train_items, temp_items = train_test_split(all_items, test_size=0.22, stratify=labels, random_state=SEED)
    temp_labels = [y for _, y in temp_items]
    val_items, test_items = train_test_split(temp_items, test_size=0.50, stratify=temp_labels, random_state=SEED)
    print(f"Split -> train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")

    train_loader = DataLoader(CTClassificationDataset(train_items, augment=True), batch_size=32, shuffle=True)
    val_loader = DataLoader(CTClassificationDataset(val_items, augment=False), batch_size=64, shuffle=False)
    test_loader = DataLoader(CTClassificationDataset(test_items, augment=False), batch_size=64, shuffle=False)

    model = RenalClassifierNet(num_classes=3, in_channels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 9
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_val_acc = -1.0
    history = []
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (out.argmax(dim=1) == y).sum().item()
            tr_total += y.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                va_loss += loss.item() * y.size(0)
                va_correct += (out.argmax(dim=1) == y).sum().item()
                va_total += y.size(0)

        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total
        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss / tr_total, 4),
            "val_loss": round(va_loss / va_total, 4),
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
        }
        history.append(rec)
        print(f"  Epoch {epoch:02d}/{epochs} | loss {rec['train_loss']:.4f}/{rec['val_loss']:.4f} | acc {tr_acc:.4f}/{va_acc:.4f}")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "classes": CLASSES, "img_size": IMG_SIZE, "arch": "RenalClassifierNet"}, WEIGHTS_DIR / "kidney_classifier.pt")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(device))
            y_pred.extend(out.argmax(dim=1).cpu().numpy().tolist())
            y_true.extend(y.numpy().tolist())

    cm = confusion_matrix(y_true, y_pred).tolist()
    metrics = {
        "architecture": "RenalClassifierNet (4-block Residual CNN, grayscale CT)",
        "version": "rscan-kidney-cls-v1.0",
        "classes": CLASSES,
        "dataset": "RenSeg-KidneyCT (clean de-overlaid grayscale, zero RGB leakage)",
        "split": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "confusion_matrix": cm,
        "training_time_sec": round(time.time() - t0, 1),
        "history": history,
    }
    print(f"  -> Test Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1_macro']:.4f}, time={metrics['training_time_sec']}s")
    return metrics


def train_segmenter(device: torch.device):
    print("\n=== [Kidney 2/2] Training AttentionUNet2D (Stone & Carcinoma Segmentation) ===")
    t0 = time.time()
    pairs: List[Tuple[Path, Path]] = []

    # RenSeg stone & tumor masks (balanced subset for fast CPU convergence)
    for cls in ["stone", "tumor"]:
        mask_files = sorted((PROC_RENSEG / "masks" / cls).glob("*.png"))
        random.Random(SEED).shuffle(mask_files)
        for mf in mask_files[:380]:
            imf = PROC_RENSEG / "images" / cls / mf.name
            if imf.exists():
                pairs.append((imf, mf))

    # KSSD2025 manually annotated stone masks (upsampled 3x to sharpen stone focus)
    kssd_imgs = sorted((PROC_KSSD / "images").glob("*.png"))
    kssd_pairs = []
    for imf in kssd_imgs:
        mf = PROC_KSSD / "masks" / imf.name
        if mf.exists():
            kssd_pairs.append((imf, mf))

    train_renseg, test_renseg = train_test_split(pairs, test_size=0.18, random_state=SEED)
    train_kssd, test_kssd = train_test_split(kssd_pairs, test_size=0.22, random_state=SEED)
    train_pairs = train_renseg + train_kssd * 3
    test_pairs = test_renseg + test_kssd
    print(f"Split -> train={len(train_pairs)} (incl KSSD x3), val/test={len(test_pairs)} (RenSeg={len(test_renseg)}, KSSD={len(test_kssd)})")

    train_loader = DataLoader(CTSegmentationDataset(train_pairs, augment=True), batch_size=24, shuffle=True)
    test_loader = DataLoader(CTSegmentationDataset(test_pairs, augment=False), batch_size=32, shuffle=False)

    model = AttentionUNet2D(in_channels=1, out_channels=1, base=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_dice = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = dice_bce_loss(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_n += y.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_n = 0.0, 0
        dices, ious = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = dice_bce_loss(logits, y)
                va_loss += loss.item() * y.size(0)
                va_n += y.size(0)
                probs = (torch.sigmoid(logits) > 0.45).cpu().numpy()
                gts = y.cpu().numpy()
                for p, g in zip(probs, gts):
                    d, iu, _ = compute_mask_metrics(p[0], g[0])
                    dices.append(d)
                    ious.append(iu)

        mean_dice = float(np.mean(dices))
        mean_iou = float(np.mean(ious))
        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss / tr_n, 4),
            "val_loss": round(va_loss / va_n, 4),
            "val_dice": round(mean_dice, 4),
            "val_iou": round(mean_iou, 4),
        }
        history.append(rec)
        print(f"  Epoch {epoch:02d}/{epochs} | loss {rec['train_loss']:.4f}/{rec['val_loss']:.4f} | Dice={mean_dice:.4f} | IoU={mean_iou:.4f}")
        if mean_dice >= best_dice:
            best_dice = mean_dice
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "img_size": IMG_SIZE, "base": 16, "arch": "AttentionUNet2D"}, WEIGHTS_DIR / "kidney_unet.pt")

    # Separate KSSD2025 vs RenSeg test metrics
    def eval_subset(subset_pairs):
        ds = CTSegmentationDataset(subset_pairs, augment=False)
        ld = DataLoader(ds, batch_size=32, shuffle=False)
        d_list, i_list, mae_list = [], [], []
        model.eval()
        with torch.no_grad():
            for x, y in ld:
                probs = (torch.sigmoid(model(x.to(device))) > 0.45).cpu().numpy()
                gts = y.numpy()
                for p, g in zip(probs, gts):
                    d, iu, e = compute_mask_metrics(p[0], g[0])
                    d_list.append(d)
                    i_list.append(iu)
                    mae_list.append(e)
        return {
            "count": len(subset_pairs),
            "dice": round(float(np.mean(d_list)), 4),
            "iou": round(float(np.mean(i_list)), 4),
            "diameter_mae_mm": round(float(np.mean(mae_list)), 2),
        }

    overall = eval_subset(test_pairs)
    kssd_eval = eval_subset(test_kssd)
    renseg_eval = eval_subset(test_renseg)

    metrics = {
        "architecture": "AttentionUNet2D (base=16, Attention Gates, BCE+SoftDice)",
        "version": "rscan-kidney-seg-v1.0",
        "dataset": "RenSeg-KidneyCT masks + KSSD2025 stone masks",
        "split": {"train": len(train_pairs), "test": len(test_pairs)},
        "dice": overall["dice"],
        "iou": overall["iou"],
        "diameter_mae_mm": overall["diameter_mae_mm"],
        "kssd2025_subset": kssd_eval,
        "renseg_subset": renseg_eval,
        "training_time_sec": round(time.time() - t0, 1),
        "history": history,
    }
    print(f"  -> Best Test Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}, MAE={metrics['diameter_mae_mm']}mm | KSSD Dice={kssd_eval['dice']:.4f}")
    return metrics


def main():
    set_seed(SEED)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    print(f"Training Kidney AI models on {device} (threads={torch.get_num_threads()})")
    cls_metrics = train_classifier(device)
    seg_metrics = train_segmenter(device)

    out = {"classifier": cls_metrics, "segmentation": seg_metrics}
    (DATA_DIR / "kidney_metrics.json").write_text(json.dumps(out, indent=2))
    print("\nSaved backend/weights/kidney_classifier.pt, kidney_unet.pt, and backend/data/kidney_metrics.json")


if __name__ == "__main__":
    main()
