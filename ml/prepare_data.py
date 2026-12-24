"""Merge multiple free datasets into one training folder.

Every source dataset must be ImageFolder style:
    <source>/<Plant>___<Disease>/*.jpg        (flat, classes at top level)
or  <source>/train/<Plant>___<Disease>/*.jpg  (train/val/test split)

Usage (this is how coverage grows 14 -> 50+ species, see
data/dataset_registry.json for the free sources):
    python ml/prepare_data.py --out data/merged \
        --source data/plantvillage --source data/plantdoc \
        --source data/cassava --source data/banana

Images are copied (never moved), duplicates by content hash are skipped,
and a manifest with per-class counts is written next to the output.
"""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def class_dirs(source: Path):
    for split in ("train", "val", "test", ""):
        base = source / split if split else source
        if base.is_dir():
            for d in sorted(base.iterdir()):
                if d.is_dir() and "___" in d.name:
                    yield d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, action="append", required=True)
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="Cap images per class (0 = no cap). Useful for CPU training.")
    args = ap.parse_args()

    seen_hashes, counts = set(), Counter()
    for source in args.source:
        if not source.exists():
            print(f"[skip] {source} not found")
            continue
        for cls_dir in class_dirs(source):
            dest = args.out / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for img in sorted(cls_dir.iterdir()):
                if img.suffix.lower() not in EXTS:
                    continue
                if args.max_per_class and counts[cls_dir.name] >= args.max_per_class:
                    break
                digest = hashlib.md5(img.read_bytes()).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                shutil.copy2(img, dest / f"{source.name}_{digest[:10]}{img.suffix.lower()}")
                counts[cls_dir.name] += 1
        print(f"[done] {source}")

    species = sorted({c.split("___")[0] for c in counts})
    manifest = {"classes": dict(sorted(counts.items())),
                "num_classes": len(counts), "species": species,
                "num_species": len(species), "total_images": sum(counts.values())}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in
                      ("num_species", "num_classes", "total_images")}, indent=2))
    print("Species:", ", ".join(species))


if __name__ == "__main__":
    main()
