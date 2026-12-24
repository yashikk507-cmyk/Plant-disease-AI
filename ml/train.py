"""Train MobileNetV2 (transfer learning, CPU-friendly) on merged data.

    python ml/train.py --data data/merged --epochs 15
    python ml/train.py --data data/merged --epochs 5 --max-per-class 200   # quick CPU run
    python ml/train.py --data data/merged --fine-tune                      # unfreeze top layers

Outputs models/plant_disease_cnn.keras + class_names.json + metrics.json.
The backend picks them up with zero code changes, whatever the class count.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_model(num_classes: int, img_size: int, fine_tune: bool):
    import keras
    from keras import layers

    inputs = keras.Input(shape=(img_size, img_size, 3), name="leaf_image")
    x = keras.Sequential([
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.12),
        layers.RandomZoom(0.15), layers.RandomContrast(0.15),
    ], name="data_augmentation")(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)
    backbone = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet")
    backbone.trainable = fine_tune
    if fine_tune:  # only the last blocks adapt; keeps CPU training sane
        for layer in backbone.layers[:-30]:
            layer.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_probs")(x)
    return keras.Model(inputs, outputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True,
                    help="Merged ImageFolder dir (see ml/prepare_data.py)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--img-size", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fine-tune", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    args = ap.parse_args()

    import keras
    import numpy as np
    from sklearn.metrics import classification_report

    keras.utils.set_random_seed(42)
    common = dict(directory=args.data, labels="inferred", label_mode="int",
                  image_size=(args.img_size, args.img_size),
                  batch_size=args.batch_size, seed=42)
    train_ds = keras.utils.image_dataset_from_directory(
        validation_split=0.15, subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(
        validation_split=0.15, subset="validation", **common)
    class_names = train_ds.class_names
    species = sorted({c.split("___")[0] for c in class_names})
    print(f"{len(species)} species, {len(class_names)} classes: {species}")
    autotune = __import__("tensorflow").data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    model = build_model(len(class_names), args.img_size, args.fine_tune)
    model.compile(optimizer=keras.optimizers.Adam(args.lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    args.out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(args.out / "plant_disease_cnn.keras",
                                        monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
    ]
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=args.epochs, callbacks=callbacks)

    y_true = np.concatenate([y.numpy() for _, y in val_ds])
    y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    metrics = {
        "architecture": "mobilenetv2", "img_size": args.img_size,
        "num_classes": len(class_names), "num_species": len(species),
        "species": species, "epochs_trained": len(history.history["loss"]),
        "val_accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": f"Trained with ml/train.py on {args.data}",
    }
    (args.out / "class_names.json").write_text(json.dumps(class_names, indent=2))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
