"""
Unified 4-Class YOLO Dataset Builder & Class Remapper for CivicRoute.

Merges multiple public YOLO-format datasets (e.g., Roboflow / Kaggle exports for
potholes, garbage piles, street lights, and open drains/manholes) into one clean,
validated, balanced dataset with deterministic train/val/test splits.

Canonical CivicRoute Class IDs (locked to core/vision_engine.py):
  0: pothole
  1: garbage_pile
  2: street_light
  3: open_drain_manhole
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

CANONICAL_CLASSES: tuple[str, ...] = (
    "pothole",
    "garbage_pile",
    "street_light",
    "open_drain_manhole",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


SAMPLE_MANIFEST: dict[str, Any] = {
    "notes": (
        "Point each source entry to a downloaded YOLO dataset folder containing "
        "images/ and labels/ (either flat or inside train/valid/test subfolders). "
        "class_map maps source_class_id (as string) -> CivicRoute target class name."
    ),
    "sources": [
        {
            "name": "pothole_src",
            "path": "datasets/raw/pothole_dataset",
            "class_map": {"0": "pothole"},
            "max_images": 1200,
        },
        {
            "name": "garbage_src",
            "path": "datasets/raw/garbage_dataset",
            "class_map": {"0": "garbage_pile"},
            "max_images": 1200,
        },
        {
            "name": "streetlight_src",
            "path": "datasets/raw/street_light_dataset",
            "class_map": {"0": "street_light"},
            "max_images": 1200,
        },
        {
            "name": "drain_manhole_src",
            "path": "datasets/raw/open_drain_manhole_dataset",
            "class_map": {"0": "open_drain_manhole"},
            "max_images": 1200,
        },
        {
            "name": "clean_street_negatives",
            "path": "datasets/raw/background_negatives",
            "class_map": {},
            "is_negative_only": True,
            "max_images": 300,
        },
    ],
}


def _find_label_for_image(image_path: Path, source_root: Path) -> Path | None:
    """Locate matching YOLO .txt label file across common Roboflow/Kaggle layouts."""
    # Case 1: .../images/<split>/foo.jpg -> .../labels/<split>/foo.txt
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            candidate_parts = parts[:idx] + ["labels"] + parts[idx + 1 :]
            candidate = Path(*candidate_parts).with_suffix(".txt")
            if candidate.is_file():
                return candidate

    # Case 2: Sibling .txt file in the same directory
    sibling = image_path.with_suffix(".txt")
    if sibling.is_file():
        return sibling

    # Case 3: Flat labels/ folder under source_root
    flat_label = source_root / "labels" / f"{image_path.stem}.txt"
    if flat_label.is_file():
        return flat_label

    return None


def _parse_and_remap_label_line(
    line: str, class_map: dict[int, int]
) -> str | None:
    """
    Parse one YOLO label line (detection box or segmentation polygon),
    remap class_id into CivicRoute canonical ID, clip to [0, 1], and validate area.
    """
    tokens = line.strip().split()
    if len(tokens) < 5:
        return None

    try:
        src_cls = int(float(tokens[0]))
        coords = [float(v) for v in tokens[1:]]
    except ValueError:
        return None

    if src_cls not in class_map:
        return None
    target_cls = class_map[src_cls]

    if len(coords) == 4:
        cx, cy, w, h = coords
        x1 = max(0.0, min(1.0, cx - w / 2.0))
        y1 = max(0.0, min(1.0, cy - h / 2.0))
        x2 = max(0.0, min(1.0, cx + w / 2.0))
        y2 = max(0.0, min(1.0, cy + h / 2.0))
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        # Convert YOLO segmentation polygon [x1, y1, x2, y2, ...] to axis-aligned bbox
        xs = [max(0.0, min(1.0, coords[i])) for i in range(0, len(coords), 2)]
        ys = [max(0.0, min(1.0, coords[i + 1])) for i in range(0, len(coords), 2)]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    else:
        return None

    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1e-4 or bh <= 1e-4:
        return None

    ncx = (x1 + x2) / 2.0
    ncy = (y1 + y2) / 2.0
    return f"{target_cls} {ncx:.6f} {ncy:.6f} {bw:.6f} {bh:.6f}"


def _collect_source_samples(
    source_cfg: dict[str, Any], rng: random.Random
) -> list[tuple[str, Path, list[str]]]:
    """Collect and remap valid (sample_id, image_path, remapped_label_lines) for one source."""
    name = str(source_cfg["name"]).strip()
    root = Path(source_cfg["path"])
    if not root.exists():
        print(f"[WARN] Skipping missing source directory: {root}")
        return []

    is_negative_only = bool(source_cfg.get("is_negative_only", False))
    max_images = int(source_cfg.get("max_images", 0))

    raw_map = source_cfg.get("class_map", {})
    class_map: dict[int, int] = {}
    for src_k, target_name in raw_map.items():
        if target_name not in CANONICAL_CLASSES:
            raise ValueError(
                f"Source '{name}' maps to unknown class '{target_name}'. "
                f"Allowed: {CANONICAL_CLASSES}"
            )
        class_map[int(src_k)] = CANONICAL_CLASSES.index(target_name)

    image_paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    rng.shuffle(image_paths)

    samples: list[tuple[str, Path, list[str]]] = []
    for idx, img_path in enumerate(image_paths):
        sample_id = f"{name}__{idx:05d}_{img_path.stem}"

        if is_negative_only:
            samples.append((sample_id, img_path, []))
        else:
            label_path = _find_label_for_image(img_path, root)
            if label_path is None:
                continue
            remapped_lines: list[str] = []
            for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parsed = _parse_and_remap_label_line(raw_line, class_map)
                if parsed is not None:
                    remapped_lines.append(parsed)

            # Skip unlabeled images from positive sources so we don't inject false negatives
            if not remapped_lines:
                continue
            samples.append((sample_id, img_path, remapped_lines))

        if max_images > 0 and len(samples) >= max_images:
            break

    print(f"[INFO] Source '{name}': collected {len(samples)} valid samples from {root}")
    return samples


def _validate_safe_output_dir(output_dir: Path, source_roots: list[Path]) -> Path:
    """Refuse dangerous or destructive target directories before staging."""
    resolved = output_dir.expanduser().resolve()
    forbidden = {
        resolved.anchor and Path(resolved.anchor),
        Path.home().resolve(),
        Path.cwd().resolve(),
    }
    if resolved == resolved.parent or resolved in forbidden:
        raise ValueError(f"Refusing unsafe output directory: {resolved}")

    for src in source_roots:
        src_resolved = src.expanduser().resolve()
        if resolved == src_resolved or resolved in src_resolved.parents:
            raise ValueError(
                f"Output directory ({resolved}) must not overwrite or enclose source directory ({src_resolved})."
            )
    return resolved


def merge_datasets(
    manifest_path: Path,
    output_dir: Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Path:
    """Execute dataset unification into a staging folder and atomically swap into place."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio + val_ratio must be strictly between 0 and 1.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources", [])
    if not sources:
        raise ValueError("Manifest contains no 'sources' entries.")

    source_roots = [Path(src["path"]) for src in sources if "path" in src]
    resolved_out = _validate_safe_output_dir(output_dir, source_roots)

    rng = random.Random(seed)
    all_samples: list[tuple[str, Path, list[str]]] = []
    for src in sources:
        all_samples.extend(_collect_source_samples(src, rng))

    if not all_samples:
        raise RuntimeError("No valid images/labels collected across manifest sources.")

    buckets: dict[str, list[tuple[str, Path, list[str]]]] = {}
    for sample in all_samples:
        lines = sample[2]
        bucket_key = lines[0].split()[0] if lines else "background"
        buckets.setdefault(bucket_key, []).append(sample)

    splits: dict[str, list[tuple[str, Path, list[str]]]] = {"train": [], "val": [], "test": []}
    for bucket_items in buckets.values():
        rng.shuffle(bucket_items)
        n = len(bucket_items)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else (1 if n == 2 else 0)
        if n_train + n_val > n:
            n_val = max(0, n - n_train)

        splits["train"].extend(bucket_items[:n_train])
        splits["val"].extend(bucket_items[n_train : n_train + n_val])
        splits["test"].extend(bucket_items[n_train + n_val :])

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    staging_dir = resolved_out.parent / f".{resolved_out.name}_staging_{token}"
    backup_dir = resolved_out.parent / f".{resolved_out.name}_backup_{token}"

    split_class_counts: dict[str, Counter[str]] = {}
    try:
        for split_name, items in splits.items():
            img_out_dir = staging_dir / "images" / split_name
            lbl_out_dir = staging_dir / "labels" / split_name
            img_out_dir.mkdir(parents=True, exist_ok=True)
            lbl_out_dir.mkdir(parents=True, exist_ok=True)

            counts: Counter[str] = Counter()
            for sample_id, src_img, lbl_lines in items:
                dst_img = img_out_dir / f"{sample_id}{src_img.suffix.lower()}"
                dst_lbl = lbl_out_dir / f"{sample_id}.txt"
                shutil.copy2(src_img, dst_img)
                dst_lbl.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

                if not lbl_lines:
                    counts["background"] += 1
                else:
                    for ln in lbl_lines:
                        cid = int(ln.split()[0])
                        counts[CANONICAL_CLASSES[cid]] += 1

            split_class_counts[split_name] = counts

        # Point YAML path to final destination before swapping staging into place
        yaml_lines = [
            f"path: {resolved_out.as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            f"nc: {len(CANONICAL_CLASSES)}",
            "names:",
        ]
        for cid, cname in enumerate(CANONICAL_CLASSES):
            yaml_lines.append(f"  {cid}: {cname}")
        (staging_dir / "civic_dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

        # Atomic-style swap: preserve existing output until staging replacement succeeds
        had_existing = resolved_out.exists()
        if had_existing:
            resolved_out.rename(backup_dir)
        try:
            staging_dir.rename(resolved_out)
        except Exception:
            if had_existing and backup_dir.exists() and not resolved_out.exists():
                backup_dir.rename(resolved_out)
            raise
        if had_existing and backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    yaml_path = resolved_out / "civic_dataset.yaml"
    print("\n=== Unified CivicRoute Dataset Summary ===")
    for split_name in ("train", "val", "test"):
        print(f"  {split_name:5s}: {len(splits[split_name]):4d} images | boxes={dict(split_class_counts[split_name])}")
    print(f"Dataset YAML written to: {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and remap 4-class YOLO civic datasets.")
    parser.add_argument("--init-manifest", type=Path, help="Write a starter dataset_manifest.json and exit.")
    parser.add_argument("--manifest", type=Path, help="Path to dataset_manifest.json.")
    parser.add_argument("--output", type=Path, default=Path("datasets/civic_merged"), help="Output unified dataset directory.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.init_manifest:
        args.init_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.init_manifest.write_text(json.dumps(SAMPLE_MANIFEST, indent=2) + "\n", encoding="utf-8")
        print(f"Starter manifest written to: {args.init_manifest}")
        return

    if not args.manifest:
        parser.error("Provide --manifest <path> or --init-manifest <path>.")

    merge_datasets(
        args.manifest,
        args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()