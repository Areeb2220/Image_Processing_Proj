"""
R-SCAN AI — Medical Image I/O (DICOM / NIfTI / PNG / JPG)
Handles:
  - .dcm via pydicom with Hounsfield Unit (HU) RescaleSlope/RescaleIntercept & metadata extraction
  - .nii / .nii.gz via nibabel with multi-slice PNG preview generation & voxel spacing extraction
  - .png / .jpg / .jpeg via Pillow / OpenCV (always converts cleanly to grayscale uint8 for AI)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _window_to_uint8(arr: np.ndarray, low: float, high: float) -> np.ndarray:
    clipped = np.clip(arr.astype(np.float32), low, high)
    norm = (clipped - low) / max(1e-6, (high - low))
    return (norm * 255.0).clip(0, 255).astype(np.uint8)


def _robust_normalize_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    p1, p99 = np.percentile(arr, [1.0, 99.5])
    if p99 <= p1:
        p1, p99 = float(arr.min()), float(arr.max())
    if p99 <= p1:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - p1) / (p99 - p1) * 255.0, 0, 255).astype(np.uint8)


def load_medical_image(
    file_path: Path,
    study_dir: Path,
    module: str = "kidney",
    user_pixel_spacing_mm: Optional[float] = None,
    slice_index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Loads a medical scan and returns:
      - gray_uint8: 2D uint8 grayscale image (normalized for viewing & AI)
      - hu_array: optional float32 raw HU array (for DICOM CT)
      - pixel_spacing_mm: float
      - calibration_source: str
      - file_format: str
      - metadata: dict
      - slice_urls: list[str] (populated for multi-slice NIfTI volumes)
      - selected_slice: int
    """
    name_lower = file_path.name.lower()
    study_dir.mkdir(parents=True, exist_ok=True)
    metadata: Dict[str, Any] = {}
    hu_array: Optional[np.ndarray] = None
    slice_urls: List[str] = []
    selected_slice = 0
    header_spacing: Optional[float] = None

    if name_lower.endswith(".dcm"):
        import pydicom

        ds = pydicom.dcmread(str(file_path))
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        modality_tag = str(getattr(ds, "Modality", "CT" if module == "kidney" else "MR"))
        metadata = {
            "dicom_modality": modality_tag,
            "manufacturer": str(getattr(ds, "Manufacturer", "Unknown")),
            "slice_thickness_mm": float(getattr(ds, "SliceThickness", 0.0)) or None,
            "magnetic_field_strength": float(getattr(ds, "MagneticFieldStrength", 0.0)) or None,
            "echo_time": float(getattr(ds, "EchoTime", 0.0)) or None,
            "repetition_time": float(getattr(ds, "RepetitionTime", 0.0)) or None,
            "series_description": str(getattr(ds, "SeriesDescription", "")),
        }
        ps = getattr(ds, "PixelSpacing", None)
        if ps and len(ps) >= 1:
            header_spacing = float(ps[0])
            metadata["pixel_spacing_xy"] = [round(float(ps[0]), 4), round(float(ps[1]), 4)]

        if modality_tag == "CT" or module == "kidney":
            hu_array = arr * slope + intercept
            metadata["hu_min"] = round(float(hu_array.min()), 1)
            metadata["hu_max"] = round(float(hu_array.max()), 1)
            # Standard abdominal/renal soft-tissue + stone-preserving window
            gray_uint8 = _window_to_uint8(hu_array, low=-160.0, high=420.0)
        else:
            wc = getattr(ds, "WindowCenter", None)
            ww = getattr(ds, "WindowWidth", None)
            if wc is not None and ww is not None:
                c = float(wc[0] if isinstance(wc, pydicom.multival.MultiValue) else wc)
                w = float(ww[0] if isinstance(ww, pydicom.multival.MultiValue) else ww)
                gray_uint8 = _window_to_uint8(arr, c - w / 2.0, c + w / 2.0)
            else:
                gray_uint8 = _robust_normalize_uint8(arr)
        file_format = "DICOM"

    elif name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
        import nibabel as nib

        nii = nib.load(str(file_path))
        vol = np.asarray(nii.dataobj, dtype=np.float32)
        if vol.ndim == 4:
            vol = vol[..., 0]
        zooms = nii.header.get_zooms()
        if len(zooms) >= 2 and float(zooms[0]) > 0:
            header_spacing = float(zooms[0])
        metadata = {
            "volume_shape": list(vol.shape),
            "voxel_zooms_mm": [round(float(z), 3) for z in zooms[:3]],
        }
        # Determine slice axis (smallest axis is usually slice dimension for sagittal/axial slabs)
        axis = int(np.argmin(vol.shape))
        n_slices = int(vol.shape[axis])
        selected_slice = slice_index if (slice_index is not None and 0 <= slice_index < n_slices) else n_slices // 2

        # Save up to 24 evenly spaced preview slices for interactive PACS scrubbing
        step = max(1, n_slices // 24)
        sample_indices = list(range(0, n_slices, step))
        if selected_slice not in sample_indices:
            sample_indices.append(selected_slice)
            sample_indices.sort()

        for s_idx in sample_indices:
            sl = np.take(vol, s_idx, axis=axis)
            sl_u8 = _window_to_uint8(sl, -160.0, 420.0) if (module == "kidney" and vol.min() < -100) else _robust_normalize_uint8(sl)
            sl_u8 = np.rot90(sl_u8)
            sl_name = f"slice_{s_idx:03d}.png"
            cv2.imwrite(str(study_dir / sl_name), sl_u8)
            slice_urls.append(f"/static/uploads/{study_dir.name}/{sl_name}")

        chosen = np.take(vol, selected_slice, axis=axis)
        if module == "kidney" and vol.min() < -100:
            hu_array = np.rot90(chosen)
            gray_uint8 = _window_to_uint8(hu_array, -160.0, 420.0)
        else:
            gray_uint8 = np.rot90(_robust_normalize_uint8(chosen))
        file_format = "NIfTI"
        metadata["num_slices"] = n_slices
        metadata["selected_slice"] = selected_slice

    else:
        pil = Image.open(str(file_path))
        arr = np.array(pil)
        if arr.ndim == 3:
            # Handle RGBA/RGB cleanly — take luminance
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            gray_uint8 = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        elif arr.dtype == np.uint16:
            gray_uint8 = _robust_normalize_uint8(arr)
        else:
            gray_uint8 = arr.astype(np.uint8)
        file_format = file_path.suffix.lstrip(".").upper() or "PNG"
        metadata = {"original_resolution": [int(gray_uint8.shape[1]), int(gray_uint8.shape[0])]}

    # Resize huge images moderately while preserving aspect ratio (keep <= 768px for crisp fast rendering)
    h, w = gray_uint8.shape[:2]
    if max(h, w) > 768:
        scale = 768.0 / max(h, w)
        gray_uint8 = cv2.resize(gray_uint8, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if hu_array is not None:
            hu_array = cv2.resize(hu_array, (gray_uint8.shape[1], gray_uint8.shape[0]), interpolation=cv2.INTER_LINEAR)
        if header_spacing is not None:
            header_spacing = header_spacing / scale

    # Calibration priority: DICOM/NIfTI header > User explicit input > Modality estimated default
    if header_spacing is not None and header_spacing > 0.05:
        pixel_spacing_mm = float(header_spacing)
        calibration_source = f"{file_format} Header"
    elif user_pixel_spacing_mm is not None and user_pixel_spacing_mm > 0.05:
        pixel_spacing_mm = float(user_pixel_spacing_mm)
        calibration_source = "User Calibrated"
    else:
        pixel_spacing_mm = 0.65 if module == "kidney" else 0.625
        calibration_source = "Estimated Default (no DICOM header)"

    return {
        "gray_uint8": gray_uint8,
        "hu_array": hu_array,
        "pixel_spacing_mm": round(pixel_spacing_mm, 4),
        "calibration_source": calibration_source,
        "file_format": file_format,
        "metadata": metadata,
        "slice_urls": slice_urls,
        "selected_slice": selected_slice,
    }
