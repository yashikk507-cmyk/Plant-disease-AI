"""Central configuration. Paths are relative to the project root so the app
runs identically on Windows and Linux, from any working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"
UPLOAD_DIR = ROOT / "uploads"
DB_PATH = ROOT / "plant_disease.db"

MODEL_PATH = MODELS_DIR / "plant_disease_cnn.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = MODELS_DIR / "metrics.json"
DISEASES_PATH = DATA_DIR / "diseases.json"
TREATMENTS_PATH = DATA_DIR / "treatments.json"
REGISTRY_PATH = DATA_DIR / "dataset_registry.json"

IMG_SIZE = 224
TOP_K = 3
# Below this top-1 confidence the leaf is probably outside the trained classes.
UNKNOWN_THRESHOLD = 0.5
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
