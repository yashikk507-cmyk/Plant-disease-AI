"""Evaluate the shipped model on a labelled ImageFolder directory.

    python ml/evaluate.py --data data/merged
Prints accuracy, macro F1 and the weakest classes (where to add data next).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=ROOT / "models/plant_disease_cnn.keras")
    args = ap.parse_args()

    import keras
    import numpy as np
    from sklearn.metrics import classification_report

    class_names = json.loads((ROOT / "models/class_names.json").read_text())
    ds = keras.utils.image_dataset_from_directory(
        args.data, labels="inferred", label_mode="int",
        image_size=(160, 160), batch_size=32, shuffle=False,
        class_names=class_names)
    model = keras.models.load_model(args.model, compile=False)
    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)
    print(classification_report(y_true, y_pred, target_names=class_names,
                                zero_division=0))


if __name__ == "__main__":
    main()
