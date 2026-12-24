"""API tests. Run:  .venv/bin/python -m pytest tests/ -q"""
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "mango___anthracnose.jpg"


def test_health_and_coverage():
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok" and health["model_loaded"]
        assert health["classes"] == 269 and health["species"] == 63
        coverage = client.get("/api/coverage").json()
        assert coverage["goal_species"] == 60
        assert coverage["trained_species"] == 63  # distinct species, deduped


def test_predict_sample_leaf():
    with TestClient(app) as client:
        with SAMPLE.open("rb") as fh:
            res = client.post("/api/predict",
                              files={"file": ("leaf.jpg", fh, "image/jpeg")})
        assert res.status_code == 200
        body = res.json()
        assert len(body["top_results"]) == 3
        assert body["prediction"]["plant"] == "Mango"
        assert body["disease_info"]["treatment"]
        # medicine advice integrated (269-class treatments.json)
        assert body["treatment"] and body["treatment"]["medicine"]
        med = body["treatment"]["medicine"][0]
        assert med["generic_name"] and med["dosage_per_litre"]
        assert "label" in body["treatment"]["safety_disclaimer"]
        assert body["gradcam_image"].startswith("data:image/png;base64,")
        stats = client.get("/api/stats").json()
        assert stats["total_scans"] >= 1
        assert client.get("/api/history").json()


def test_rejects_non_image():
    with TestClient(app) as client:
        res = client.post("/api/predict",
                          files={"file": ("x.txt", b"not an image", "text/plain")})
        assert res.status_code == 400


def test_edge_cases():
    with TestClient(app) as client:
        # empty upload
        res = client.post("/api/predict", files={"file": ("x.jpg", b"", "image/jpeg")})
        assert res.status_code == 400
        # corrupt image bytes with image extension
        res = client.post("/api/predict", files={"file": ("x.jpg", b"\xff\xd8\xff not really", "image/jpeg")})
        assert res.status_code == 400
        # wrong extension
        res = client.post("/api/predict", files={"file": ("x.exe", b"MZ1234", "application/octet-stream")})
        assert res.status_code == 400
        # all read endpoints answer
        for url in ["/api/health", "/api/model", "/api/diseases", "/api/coverage", "/api/history", "/api/stats", "/api/treatments", "/"]:
            assert client.get(url).status_code == 200, url


def test_non_leaf_is_unknown_not_a_disease():
    import io

    from PIL import Image, ImageDraw

    # dark image with a golden ring — no leaf at all
    img = Image.new("RGB", (256, 256), (20, 12, 18))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 90, 206, 170], outline=(212, 160, 32), width=14)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    with TestClient(app) as client:
        res = client.post("/api/predict",
                          files={"file": ("ring.jpg", buf.getvalue(), "image/jpeg")})
        assert res.status_code == 200
        body = res.json()
        assert body["unknown"] is True and body["not_leaf"] is True
        assert "not look like a leaf" in body["message"]
        assert body["treatment"] is None  # no medicine for non-leaf


def test_low_confidence_leaf_is_possible_match_not_outside_coverage():
    sample = ROOT / "samples" / "Apple___Apple_scab.jpg"
    with TestClient(app) as client:
        with sample.open("rb") as fh:
            res = client.post("/api/predict",
                              files={"file": ("apple.jpg", fh, "image/jpeg")})
        body = res.json()
        assert body["not_leaf"] is False
        assert body["status"] in ("low_confidence", "ok")  # TTA may lift it over 50%
        assert body["prediction"]["class_name"] == "apple___apple_scab"
        assert "outside coverage" not in (body["message"] or "")


def test_treatments_cover_all_classes_and_ui():
    import json
    with TestClient(app) as client:
        treatments = client.get("/api/treatments").json()
        classes = json.loads((ROOT / "models" / "class_names.json").read_text())
        assert len(treatments) == 269 and set(treatments) == set(classes)
        one = client.get("/api/treatments/apple___apple_scab").json()
        assert one["medicine"][0]["dosage_per_acre_approx"]
        assert client.get("/api/treatments/nope___nope").status_code == 404
        html = client.get("/").text
        for marker in ["aurora", "glass", "bento", "skeleton", "Dawai"]:
            assert marker in html.lower() or marker in html
