"""Disease knowledge base: symptoms + medicine/treatment for every class.

Two synced JSON files, both covering all 269 trained classes:
- data/diseases.json   - plant, disease, cause, symptoms, severity
- data/treatments.json - medicine (generic name, dose/L, dose/acre, timing),
  organic option, prevention, safety disclaimer (Hinglish, farmer-friendly)
"""
import json

from .config import DISEASES_PATH, REGISTRY_PATH, TREATMENTS_PATH

_diseases: dict | None = None
_treatments: dict | None = None


def load_diseases() -> dict:
    global _diseases
    if _diseases is None:
        _diseases = json.loads(DISEASES_PATH.read_text(encoding="utf-8"))
    return _diseases


def load_treatments() -> dict:
    global _treatments
    if _treatments is None:
        if TREATMENTS_PATH.exists():
            _treatments = json.loads(TREATMENTS_PATH.read_text(encoding="utf-8"))
        else:
            _treatments = {}
    return _treatments


def get_treatment(class_name: str) -> dict:
    """Medicine/treatment advice for one class (never raises)."""
    info = load_treatments().get(class_name)
    if info:
        return info
    plant, _, disease = class_name.partition("___")
    healthy = disease == "healthy"
    return {
        "plant": plant.replace("_", " "), "disease": disease.replace("_", " "),
        "healthy": healthy, "category": "healthy" if healthy else "unknown",
        "medicine": [],
        "immediate_action": ("Koi dawai nahi chahiye. Paudha swasth lag raha hai."
                             if healthy else
                             "Is bimari ki dawai abhi database mein nahi hai - "
                             "local agriculture expert / KVK ko dikhao."),
        "organic_home_option": "", "prevention_extra": "",
        "recommendation_confidence": "low",
        "dosage_note": "Dose packet label ke hisaab se hi rakho.",
        "safety_disclaimer": ("Dawai istemal se pehle packet ka label zaroor padho. "
                              "Ye general salah hai, pakki prescription nahi."),
    }


def get_info(class_name: str) -> dict:
    info = load_diseases().get(class_name)
    if info:
        return info
    plant, _, disease = class_name.partition("___")
    return {
        "plant": plant.replace("_", " "), "disease": disease.replace("_", " "),
        "healthy": disease == "healthy", "cause": "Unknown",
        "symptoms": "Not in knowledge base yet",
        "treatment": "Consult a local agriculture expert.",
        "prevention": "Sanitation, rotation, resistant varieties.",
        "severity": "Unknown",
    }


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}
