"""R-SCAN AI Backend Configuration"""

from pathlib import Path
import os

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = BACKEND_DIR / "data"
WEIGHTS_DIR = BACKEND_DIR / "weights"
STATIC_DIR = BACKEND_DIR / "static"
SAMPLES_KIDNEY_DIR = STATIC_DIR / "samples" / "kidney"
SAMPLES_SPINE_DIR = STATIC_DIR / "samples" / "spine"
UPLOADS_DIR = STATIC_DIR / "uploads"

for _d in [DATA_DIR, WEIGHTS_DIR, SAMPLES_KIDNEY_DIR, SAMPLES_SPINE_DIR, UPLOADS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BACKEND_DIR / 'rscan_ai.db'}")
SQLITE_PATH = BACKEND_DIR / "rscan_ai.db"

CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
]
