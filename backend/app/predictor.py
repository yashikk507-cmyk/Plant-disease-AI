"""Inference: top-3 prediction, confidence tiers, unknown guard, Grad-CAM.

The class list is config-driven (models/class_names.json), so adding new
plants/diseases only means retraining and dropping in a new model + class
file — no code changes. That is how this scales to 63 species.
"""
import base64
import io
import json
import time

import numpy as np
from PIL import Image, ImageOps

from . import config
from .knowledge import get_info, get_treatment


class InvalidImageError(ValueError):
    pass


class Predictor:
    def __init__(self):
        self.model = None
        self.class_names: list[str] = []
        self.metrics: dict = {}
        self._grad_parts = None

    @property
    def loaded(self) -> bool:
        return self.model is not None and bool(self.class_names)

    def load(self) -> None:
        import keras  # heavy import, keep server start honest about it

        self.model = keras.models.load_model(config.MODEL_PATH, compile=False)
        self.class_names = json.loads(config.CLASS_NAMES_PATH.read_text())
        if config.METRICS_PATH.exists():
            self.metrics = json.loads(config.METRICS_PATH.read_text())

    # ---------- preprocessing ----------
    @staticmethod
    def _clean_rgb(raw: bytes) -> Image.Image:
        try:
            img = Image.open(io.BytesIO(raw))
            if img.size[0] * img.size[1] > 40_000_000:
                raise InvalidImageError("Image dimensions too large (max 40 megapixels).")
            img.load()
        except InvalidImageError:
            raise
        except Exception as exc:
            raise InvalidImageError("File is not a readable image.") from exc
        img = ImageOps.exif_transpose(img)
        if min(img.size) < 16:
            raise InvalidImageError("Image is too small (minimum 16x16).")
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (228, 232, 224, 255))
            img = Image.alpha_composite(bg, rgba)
        return img.convert("RGB")

    def _batch(self, rgb: Image.Image) -> np.ndarray:
        resized = rgb.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        # Blank/uniform images are rejected by _leaf_check as unknown
        # (not_leaf) rather than a 400, so the UI explains it clearly.
        return np.expand_dims(arr, axis=0)  # model rescales internally

    # ---------- leaf / out-of-distribution guard ----------
    @staticmethod
    def _largest_component(mask: np.ndarray) -> float:
        """Fraction of image in the largest connected blob of `mask`
        (computed on a 2x-downsampled mask; leaves form one big blob,
        scattered green noise does not)."""
        m = mask[::2, ::2]
        seen = np.zeros_like(m, dtype=bool)
        best = 0
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if m[i, j] and not seen[i, j]:
                    stack = [(i, j)]; seen[i, j] = True; count = 0
                    while stack:
                        x, y = stack.pop(); count += 1
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nx, ny = x + dx, y + dy
                            if (0 <= nx < m.shape[0] and 0 <= ny < m.shape[1]
                                    and m[nx, ny] and not seen[nx, ny]):
                                seen[nx, ny] = True; stack.append((nx, ny))
                    best = max(best, count)
        return best / m.size

    @classmethod
    def _leaf_check(cls, rgb: Image.Image, confidence: float) -> dict:
        """Heuristic OOD guard so non-leaf photos say unknown instead of
        hallucinating a disease (e.g. a golden-ring image scored corn
        common rust at 54.9%, just over the old flat 50% threshold).

        Measured on the 11 bundled leaf samples: vegetation (HSV hue
        35-175, sat>0.15) covers 1.7%-80% (mango anthracnose is mostly
        brown, only 1.7% green, but 13.3% brown/yellow and 91.7%
        confident); cotton is 12.5% green. So a blunt green threshold
        would break real diseased leaves. Instead the required
        confidence rises as leaf evidence falls:
          vegetation >= 10% in one blob  -> normal 50% threshold
          vegetation 3-10%               -> require >= 75%
          vegetation < 3%                -> require >= 70% AND >= 8%
                                            brown/yellow leaf colours
        Plus texture rejects: near-uniform images, and pixel noise
        (neighbour-difference / grey-std > 0.65; leaf samples <= 0.43,
        synthetic noise ~1.0). This is a heuristic, not a trained
        leaf detector: a green/brown non-leaf scene can still pass.
        """
        img = rgb.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
        hue = hsv[..., 0] / 255.0 * 360.0
        sat = hsv[..., 1] / 255.0
        val = hsv[..., 2] / 255.0
        veg = (hue >= 35) & (hue <= 175) & (sat > 0.15) & (val > 0.05)
        brown = (hue >= 10) & (hue < 50) & (sat > 0.18) & (val > 0.08)
        veg_ratio = float(veg.mean())
        veg_blob = float(cls._largest_component(veg))
        brown_ratio = float(brown.mean())
        gray = arr.mean(axis=-1)
        gray_std = float(gray.std())
        neighbour_diff = float((np.abs(np.diff(gray, axis=0)).mean()
                                + np.abs(np.diff(gray, axis=1)).mean()) / 2)
        noise_ratio = neighbour_diff / max(gray_std, 0.01)

        if gray_std < 0.015 or neighbour_diff < 0.0025:
            # leaf samples: neighbour_diff >= 0.008; smooth gradients,
            # flat illustrations and solids are <= 0.002
            required, reason = 1.01, "image is near-uniform/blank"
        elif noise_ratio > 0.65:
            required, reason = 1.01, "image looks like pixel noise, not a leaf"
        elif veg_ratio >= 0.10 and veg_blob >= 0.03:
            required, reason = config.UNKNOWN_THRESHOLD, "clear vegetation present"
        elif veg_ratio >= 0.03:
            required, reason = 0.75, "little vegetation visible"
        elif brown_ratio >= 0.08:
            required, reason = 0.70, "almost no green; only brown/yellow colours"
        else:
            required, reason = 1.01, "no leaf colours found"
        return {
            "vegetation_ratio": round(veg_ratio, 4),
            "vegetation_blob_ratio": round(veg_blob, 4),
            "brown_yellow_ratio": round(brown_ratio, 4),
            "noise_ratio": round(noise_ratio, 4),
            "required_confidence": required,
            "reason": reason,
            "passed": confidence >= required,
        }

    # ---------- Grad-CAM ----------
    def _gradcam_overlay(self, rgb: Image.Image, batch: np.ndarray, class_idx: int) -> str | None:
        """Heatmap of where the model looked, as a base64 PNG data URL."""
        try:
            import tensorflow as tf

            if self._grad_parts is None:
                layers = {l.name: l for l in self.model.layers}
                backbone = next(l for l in self.model.layers
                                if "mobilenet" in l.name or "efficientnet" in l.name)
                self._grad_parts = (
                    layers.get("mobilenet_rescale") or layers.get("efficientnet_rescale"), backbone,
                    layers["global_avg_pool"], layers["head_dense"],
                    layers["disease_probs"],
                )
            rescale, backbone, gap, dense, head = self._grad_parts
            x = tf.constant(batch)
            if rescale is not None:
                x = rescale(x, training=False)
            with tf.GradientTape() as tape:
                feats = backbone(x, training=False)
                tape.watch(feats)
                score = head(dense(gap(feats), training=False), training=False)[0, class_idx]
            grads = tape.gradient(score, feats)[0]            # (5,5,1280)
            weights = tf.reduce_mean(grads, axis=(0, 1))      # (1280,)
            cam = tf.reduce_sum(feats[0] * weights, axis=-1).numpy()
            cam = np.maximum(cam, 0)
            if cam.max() > 0:
                cam /= cam.max()
            heat = Image.fromarray(np.uint8(cam * 255)).resize(rgb.size, Image.BICUBIC)
            heat_arr = np.asarray(heat, dtype=np.float32) / 255.0
            # simple jet-like colormap: blue -> green -> yellow -> red
            r = np.clip(1.5 - np.abs(heat_arr * 4 - 3), 0, 1)
            g = np.clip(1.5 - np.abs(heat_arr * 4 - 2), 0, 1)
            b = np.clip(1.5 - np.abs(heat_arr * 4 - 1), 0, 1)
            color = np.stack([r, g, b], axis=-1)
            base = np.asarray(rgb, dtype=np.float32) / 255.0
            alpha = (heat_arr * 0.55)[..., None]
            overlay = np.uint8((base * (1 - alpha) + color * alpha) * 255)
            buf = io.BytesIO()
            Image.fromarray(overlay).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:
            return None  # explainability must never break prediction

    # ---------- main entry ----------
    def predict(self, raw: bytes, top_k: int = config.TOP_K) -> dict:
        if not self.loaded:
            raise RuntimeError("Model not loaded")
        started = time.perf_counter()
        rgb = self._clean_rgb(raw)
        batch = self._batch(rgb)
        # 4-view test-time augmentation (EfficientNetV2B3 model): original,
        # left-right flip, up-down flip, 80% centre crop. Measured on the
        # Dev-selected for the big model (2026-12-24).
        centre = rgb.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
        w, h = centre.size
        crop = centre.crop((int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9)))
        crop_batch = np.expand_dims(np.asarray(
            crop.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR),
            dtype=np.float32), axis=0)
        views = [batch, batch[:, :, ::-1, :], batch[:, ::-1, :, :], crop_batch]
        probs = np.mean([np.asarray(self.model.predict(v, verbose=0)[0],
                                     dtype=np.float64) for v in views], axis=0)
        probs = np.clip(probs, 1e-12, 1.0)
        probs /= probs.sum()
        # Merge duplicate semantic classes (same disease listed twice from
        # different source datasets). No species constraint for the big
        # model: on dev it hurt field accuracy (61.4% raw/dup vs 59.7%
        # constrained) and new-species accuracy, with only a tiny lab gain.
        idx = {name: i for i, name in enumerate(self.class_names)}
        for dup, canon in [('apple___scab', 'apple___apple_scab'),
                           ('apple___cedar_rust', 'apple___cedar_apple_rust'),
                           ('apple___rust', 'apple___cedar_apple_rust'),
                           ('corn___cercospora_spot_gray_spot',
                            'corn___cercospora_leaf_spot_gray_leaf_spot'),
                           ('corn___northern_blight', 'corn___northern_leaf_blight')]:
            if dup in idx and canon in idx:
                probs[idx[canon]] += probs[idx[dup]]
                probs[idx[dup]] = 0.0

        ranked = np.argsort(probs)[::-1]
        top = []
        for idx in ranked[:top_k]:
            name = self.class_names[int(idx)]
            info = get_info(name)
            top.append({
                "class_name": name, "plant": info["plant"],
                "disease": info["disease"], "healthy": info["healthy"],
                "confidence": round(float(probs[idx]), 4),
            })
        best = top[0]
        leaf_check = self._leaf_check(rgb, best["confidence"])
        # A real leaf under the normal 50% threshold is "unknown", not
        # "not a leaf" — only stricter leaf-evidence tiers set not_leaf.
        not_leaf = (leaf_check["required_confidence"] > config.UNKNOWN_THRESHOLD
                    and not leaf_check["passed"])
        low_confidence = (not not_leaf
                          and best["confidence"] < config.UNKNOWN_THRESHOLD)
        unknown = not_leaf or low_confidence
        status = "not_leaf" if not_leaf else "low_confidence" if low_confidence else "ok"
        tier = ("High" if best["confidence"] >= 0.8 else
                "Moderate" if best["confidence"] >= 0.55 else "Low")
        return {
            "prediction": best,
            "top_results": top,
            "confidence_tier": tier,
            "unknown": unknown,
            "not_leaf": not_leaf,
            "low_confidence": low_confidence,
            "status": status,
            "low_confidence": low_confidence,
            "status": status,
            "low_confidence": low_confidence,
            "status": status,
            "leaf_check": leaf_check,
            "message": ("Unknown — this does not look like a leaf photo "
                        f"({leaf_check['reason']}). Please upload a clear, "
                        "close-up photo of one leaf."
                        if not_leaf else
                        "This looks like a leaf, but confidence is low "
                        f"({best['confidence'] * 100:.1f}%). The top match below "
                        "is only a possibility, not a certain diagnosis — "
                        "check the top-3, or retake a clear close-up of one leaf."
                        if low_confidence else None),
            "disease_info": get_info(best["class_name"]),
            # Medicine advice; withheld when the photo is not a leaf.
            "treatment": (None if not_leaf else get_treatment(best["class_name"])),
            "gradcam_image": (None if not_leaf else
                              self._gradcam_overlay(rgb, batch, int(ranked[0]))),
            "inference_ms": round((time.perf_counter() - started) * 1000),
        }
