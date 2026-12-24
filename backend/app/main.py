"""Plant Disease AI — FastAPI backend + dashboard.

Run:  uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
Docs: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, database
from .knowledge import get_info, get_treatment, load_diseases, load_registry, load_treatments
from .predictor import InvalidImageError, Predictor

predictor = Predictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    config.UPLOAD_DIR.mkdir(exist_ok=True)
    try:
        predictor.load()
        print(f"[startup] model loaded: {len(predictor.class_names)} classes")
    except Exception as exc:  # server still serves health/docs without model
        print(f"[startup] model NOT loaded: {exc}")
    yield


app = FastAPI(
    title="Plant Disease AI",
    description="Free, CPU-friendly plant leaf disease detection. "
                "Upload a leaf photo, get disease + treatment + Grad-CAM.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/health", tags=["system"])
def health():
    return {
        "status": "ok",
        "model_loaded": predictor.loaded,
        "classes": len(predictor.class_names),
        "species": len({c.split("___")[0] for c in predictor.class_names}),
    }


@app.get("/api/model", tags=["system"])
def model_info():
    if not predictor.loaded:
        raise HTTPException(503, "Model not loaded")
    return {
        "architecture": predictor.metrics.get("architecture", "efficientnetv2b3"),
        "input_size": config.IMG_SIZE,
        "classes": predictor.class_names,
        "num_classes": len(predictor.class_names),
        "species": sorted({get_info(c)["plant"] for c in predictor.class_names}),
        "val_accuracy": predictor.metrics.get("val_accuracy"),
        "macro_f1": predictor.metrics.get("macro_f1"),
        "provenance": predictor.metrics.get("provenance"),
    }


@app.post("/api/predict", tags=["prediction"])
async def predict(file: UploadFile = File(...)):
    if not predictor.loaded:
        raise HTTPException(503, "Model not loaded yet")
    ext = Path(file.filename or "").suffix.lower()
    if ext and ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use JPG/PNG/WEBP.")
    raw = await file.read()
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    if not raw:
        raise HTTPException(400, "Empty file")
    try:
        result = predictor.predict(raw)
    except InvalidImageError as exc:
        raise HTTPException(400, str(exc))
    best = result["prediction"]
    result["history_id"] = database.save_prediction(
        file.filename, best["plant"], best["disease"], best["class_name"],
        best["confidence"], best["healthy"] and not result["unknown"], result["unknown"],
    )
    return JSONResponse(result)


@app.get("/api/diseases", tags=["knowledge"])
def diseases():
    """Full knowledge base: symptoms, treatment, prevention for every class."""
    return load_diseases()


@app.get("/api/diseases/{class_name}", tags=["knowledge"])
def disease_detail(class_name: str):
    if class_name not in load_diseases():
        raise HTTPException(404, "Unknown class")
    return get_info(class_name)


@app.get("/api/treatments", tags=["knowledge"])
def treatments():
    """Medicine/treatment advice for every class (269)."""
    return load_treatments()


@app.get("/api/treatments/{class_name}", tags=["knowledge"])
def treatment_detail(class_name: str):
    if class_name not in load_treatments():
        raise HTTPException(404, "Unknown class")
    return get_treatment(class_name)


@app.get("/api/coverage", tags=["knowledge"])
def coverage():
    """Honest species coverage today + free-dataset roadmap beyond 60."""
    registry = load_registry()
    return {
        "trained_species": len({c.split("___")[0] for c in predictor.class_names}),
        "trained_classes": len(predictor.class_names),
        "goal_species": registry.get("goal_species", 60),
        "registry": registry,
    }


@app.get("/api/history", tags=["history"])
def history(limit: int = 50):
    return database.list_history(min(max(limit, 1), 200))


@app.get("/api/stats", tags=["history"])
def stats():
    return database.stats()


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(config.FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")
