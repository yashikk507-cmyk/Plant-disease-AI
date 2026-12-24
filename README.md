# 🌿 Plant Disease AI

Free, CPU-friendly plant leaf disease detection: upload a leaf photo and get
the **disease, confidence, top-3 matches, medicine/treatment (generic name,
dose per litre + per acre, timing, organic option), prevention** and a
**Grad-CAM heatmap** showing where the AI looked. Built with FastAPI +
TensorFlow/Keras (EfficientNetV2B3 transfer learning, 224px) + SQLite.
No paid APIs, no GPU, no accounts needed to run or deploy.

## Special UI (FIXED7) + Kaggle field model (FIXED8)
Bento Grid + Glassmorphism cards on a light Aurora background, with
Skeleton Loading while the AI diagnoses. Result boxes: disease, confidence,
top-3, symptoms, prevention, medicine with dose, Grad-CAM, scan history.
Medicine data: `data/treatments.json` (all 269 classes; healthy = no
medicine, viral/no-cure diseases say so plainly). API: `GET /api/treatments`,
`GET /api/treatments/{class_name}`; `/api/predict` now also returns
`treatment` (null for non-leaf photos). Always read the medicine packet
label before spraying — this is general advice, not a prescription.

## Honest coverage (big model, 2026-12-24)

| | Today | Goal |
|---|---|---|
| Plant species | **63** | 60+ ✅ |
| Classes (plant + disease/healthy) | **269** | 250+ ✅ |
| Field-photo accuracy (750 held-out) | **71.6%** top-1, **90.4%** top-3, 85.6% correct species | 80% top-1 ❌ not reached yet |
| New-species validation (2,360 held-out) | **79.4%** top-1, 95.1% top-3 | — |
| Lab validation (5,077 held-out) | **79.0%** top-1, 90.9% top-3 | — |
| Overall held-out (8,223 photos) | **78.3%** | — |
| Model file | **56.8 MB** | under 100 MB zip ✅ |

FIXED8 (2026-12-24): head retrained with 7,527 new Kaggle field photos
(real tomato, mango, banana, PlantDoc new-only, Jalgaon, potato), MD5+dhash
deduplicated against every held-out and existing train set — no leakage.
Field top-1 jumped **59.6% → 71.6%**, top-3 **80.4% → 90.4%**, lab
76.8% → 79.0%. **80% field top-1 still not reached** — tomato field photos
remain weakest (49.5%); more correctly labelled field photos per class,
especially tomato/potato, are still the way there.

Data: previous free lab/field datasets plus 38,989 newly sourced free
images (Project-AgML/Inria Hugging Face mirrors, Zenodo; mostly CC BY 4.0),
deduplicated by MD5 + perceptual hash against every held-out set so no
test photo leaked into training. Species are counted honestly: disease
classes are never counted as plants. Exact metrics:

## Architecture

```
plant-disease-ai/
├── backend/app/
│   ├── main.py        FastAPI app: REST API + serves dashboard
│   ├── predictor.py   Inference, top-3, unknown guard, Grad-CAM
│   ├── knowledge.py   Disease knowledge base loader
│   ├── database.py    SQLite history + stats
│   └── config.py      Paths & settings (Windows/Linux safe)
├── frontend/index.html  Single-page dashboard (no build step)
├── ml/                  Training / evaluation scripts
├── data/
│   ├── diseases.json          Symptoms/treatment/prevention, all 269 classes
│   └── dataset_registry.json  Free-dataset registry
├── models/            plant_disease_cnn.keras + class_names.json + metrics.json
├── samples/           Real sample leaves to try instantly
└── tests/             API tests (pytest)
```

## Download the model (Releases)

The trained model file is too large for the repository, so it is published
in [Releases](https://github.com/yashikk507-cmyk/Plant-disease-AI/releases).
Download `plant_disease_cnn.keras` from the **v1.0** release and place it in
the `models/` folder before running the app.

## Quick start

**Windows:** double-click `RUN_WINDOWS.bat`
**Linux/macOS:** `./run_linux.sh`
Open http://127.0.0.1:8000 on the laptop — try a leaf from `samples/`.
**Phone (same Wi-Fi):** find the laptop IP with `ipconfig` in Windows CMD
(IPv4 Address, e.g. 192.168.1.5), then open `http://192.168.1.5:8000` on
the phone. Allow Windows Firewall if asked. Both links are also printed
when the server starts.
API docs (Swagger): http://127.0.0.1:8000/docs

## API

| Endpoint | What it does |
|---|---|
| `POST /api/predict` | Upload leaf image → top-3, confidence tier, disease info, Grad-CAM, saved to history |
| `GET /api/health` | Status, model loaded, class/species counts |
| `GET /api/model` | Architecture, classes, species, accuracy, provenance |
| `GET /api/diseases` | Full knowledge base (269 classes) |
| `GET /api/coverage` | Trained coverage vs 60+ goal + dataset registry |
| `GET /api/history?limit=50` | Recent scans |
| `GET /api/stats` | Total/healthy/diseased scans, most common diseases |

Low-confidence uploads (< 50%) are flagged **unknown** instead of being
forced into a wrong class. Non-leaf images are rejected by a leaf guard.

## Limitations

- Field top-1 is 71.6%, not 80%. Top-3 contains the right answer 90.4%
  of the time on held-out field photos — always check the top-3.
- Lab accuracy (79.0%) is lower than the old 50-plant model because the
  model now separates 269 classes and was trained for field photos.
- A diagnosis supports, not replaces, a local agriculture expert.
  Always follow local pesticide label instructions.
