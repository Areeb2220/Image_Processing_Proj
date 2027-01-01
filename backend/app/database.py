"""R-SCAN AI Study Persistence Layer (SQLite, schema portable to PostgreSQL)."""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.config import SQLITE_PATH


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS studies (
                id TEXT PRIMARY KEY,
                module TEXT NOT NULL,
                patient_id TEXT,
                patient_age TEXT,
                patient_sex TEXT,
                filename TEXT NOT NULL,
                file_format TEXT NOT NULL,
                modality TEXT,
                source_dataset TEXT,
                original_url TEXT NOT NULL,
                overlay_url TEXT,
                mask_url TEXT,
                gt_mask_url TEXT,
                slices_json TEXT,
                summary_label TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                pixel_spacing_mm REAL,
                calibration_source TEXT,
                findings_json TEXT NOT NULL,
                measurements_json TEXT NOT NULL,
                model_version TEXT NOT NULL,
                metadata_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    for k, out_k in [
        ("findings_json", "findings"),
        ("measurements_json", "measurements"),
        ("slices_json", "slices"),
        ("metadata_json", "metadata"),
    ]:
        raw = d.pop(k, None)
        try:
            d[out_k] = json.loads(raw) if raw else ([] if out_k in ("findings", "slices") else {})
        except Exception:
            d[out_k] = [] if out_k in ("findings", "slices") else {}
    return d


def insert_study(study: Dict[str, Any]) -> Dict[str, Any]:
    created_at = study.get("created_at") or datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO studies (
                id, module, patient_id, patient_age, patient_sex, filename, file_format,
                modality, source_dataset, original_url, overlay_url, mask_url, gt_mask_url,
                slices_json, summary_label, severity, confidence, pixel_spacing_mm,
                calibration_source, findings_json, measurements_json, model_version,
                metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                study["id"],
                study["module"],
                study.get("patient_id") or "ANON",
                study.get("patient_age") or "N/A",
                study.get("patient_sex") or "U",
                study["filename"],
                study["file_format"],
                study.get("modality") or ("Axial CT" if study["module"] == "kidney" else "Sagittal MRI"),
                study.get("source_dataset") or "User Upload",
                study["original_url"],
                study.get("overlay_url"),
                study.get("mask_url"),
                study.get("gt_mask_url"),
                json.dumps(study.get("slices") or []),
                study["summary_label"],
                study["severity"],
                float(study["confidence"]),
                float(study["pixel_spacing_mm"]) if study.get("pixel_spacing_mm") is not None else None,
                study.get("calibration_source") or "Estimated Default",
                json.dumps(study.get("findings") or []),
                json.dumps(study.get("measurements") or {}),
                study["model_version"],
                json.dumps(study.get("metadata") or {}),
                created_at,
            ),
        )
        conn.commit()
    return get_study(study["id"])  # type: ignore[return-value]


def list_studies(limit: int = 100, module: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if module in ("kidney", "spine"):
            rows = conn.execute(
                "SELECT * FROM studies WHERE module = ? ORDER BY created_at DESC LIMIT ?",
                (module, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM studies ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_study(study_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM studies WHERE id = ?", (study_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_study(study_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM studies WHERE id = ?", (study_id,))
        conn.commit()
    return cur.rowcount > 0


def count_studies() -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) FROM studies").fetchone()
    return int(row[0]) if row else 0
