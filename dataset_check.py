"""
Step 1 - Dataset preparation and annotation verification
Project: Application of YOLO for Plastic Bottle Detection and Classification
         as Defective or Intact (Smart Manufacturing IN317, Group 2)

Follows the proposal, Section 5.1 / 5.2 (first two stages):
  1. Verify the image files, class names and annotations.
  2. Check the file structure and that annotations are consistent with images.
  3. Verify the existing Roboflow train/valid/test split (record counts per subset,
     check that augmented copies of the same source photo are not shared across splits).
  4. Look for duplicate images and annotation errors.
  5. Save sample images with ground-truth boxes for visual review.

Usage (from the project folder):
    python dataset_check.py --data data/roboflow_original/data.yaml --out reports/check_original
    python dataset_check.py --data data/dataset_602020/data.yaml --out reports/check_602020

Outputs (in --out):
    summary.json           counts per split/class, problems found
    problems.csv           every file-level issue (missing label, bad box, ...)
    samples_<split>/*.jpg  images with ground-truth boxes drawn
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train": "train", "val": "valid", "test": "test"}
COLORS = {0: (230, 40, 40), 1: (40, 170, 60)}  # Defect = red, Intact = green


def source_id(img_path: Path) -> str:
    """Roboflow names files '<original>_jpg.rf.<hash>.jpg'; the part before '.rf.'
    identifies the source photo shared by all augmented copies."""
    return img_path.name.split(".rf.")[0]


def file_md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def read_labels(label_path: Path, nc: int, problems: list, img_name: str):
    boxes = []
    for i, line in enumerate(label_path.read_text().strip().splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            # 5+ values with an even count after the class id may be a polygon (segmentation)
            problems.append((img_name, f"line {i}: expected 5 values, got {len(parts)}"))
            continue
        try:
            c = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            problems.append((img_name, f"line {i}: non-numeric value"))
            continue
        if not 0 <= c < nc:
            problems.append((img_name, f"line {i}: class id {c} outside 0..{nc-1}"))
            continue
        if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            problems.append((img_name, f"line {i}: box values not normalised in (0,1]"))
            continue
        if x - w / 2 < -0.01 or x + w / 2 > 1.01 or y - h / 2 < -0.01 or y + h / 2 > 1.01:
            problems.append((img_name, f"line {i}: box extends outside image"))
        if w * h < 0.0005:
            problems.append((img_name, f"line {i}: very small box (w*h={w*h:.5f}), check it"))
        boxes.append((c, x, y, w, h))
    return boxes


def draw_boxes(img_path: Path, boxes, names, out_path: Path):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    for c, x, y, w, h in boxes:
        x1, y1, x2, y2 = (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H
        col = COLORS.get(c, (40, 90, 230))
        d.rectangle([x1, y1, x2, y2], outline=col, width=3)
        d.text((x1 + 3, max(0, y1 - 12)), names[c], fill=col)
    im.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--out", default="reports/check")
    ap.add_argument("--samples", type=int, default=15, help="images to draw per split")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    data_yaml = Path(args.data).resolve()
    root = data_yaml.parent
    cfg = yaml.safe_load(data_yaml.read_text())
    names, nc = cfg["names"], cfg["nc"]
    assert len(names) == nc, f"nc={nc} but {len(names)} names"
    print(f"Classes: {dict(enumerate(names))}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = []          # (split, file, issue)
    summary = {"classes": dict(enumerate(names)), "splits": {}}
    sources_per_split = {}
    hashes = defaultdict(list)  # md5 -> [(split, file)]

    for key, folder in SPLITS.items():
        img_dir = root / folder / "images"
        lbl_dir = root / folder / "labels"
        if not img_dir.exists():
            # data.yaml paths like '../train/images' are relative to the yaml in some exports
            alt = (root / cfg.get(key, "")).resolve()
            img_dir = alt if alt.exists() else img_dir
            lbl_dir = img_dir.parent / "labels"
        if not img_dir.exists():
            print(f"[{folder}] image folder not found: {img_dir}")
            continue

        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        lbls = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else set()
        box_count = Counter()
        imgs_with_class = Counter()
        sizes = Counter()
        empty, missing = 0, 0
        all_boxes = {}
        split_problems = []

        for p in imgs:
            hashes[file_md5(p)].append((folder, p.name))
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    sizes[im.size] += 1
            except Exception as e:
                split_problems.append((p.name, f"unreadable image: {e}"))
                continue
            lp = lbl_dir / f"{p.stem}.txt"
            if not lp.exists():
                missing += 1
                split_problems.append((p.name, "no label file"))
                continue
            boxes = read_labels(lp, nc, split_problems, p.name)
            if not boxes:
                empty += 1
            all_boxes[p] = boxes
            for c in {b[0] for b in boxes}:
                imgs_with_class[names[c]] += 1
            box_count.update(names[b[0]] for b in boxes)

        orphan_labels = lbls - {p.stem for p in imgs}
        for s in sorted(orphan_labels):
            split_problems.append((s + ".txt", "label file with no matching image"))

        srcs = {source_id(p) for p in imgs}
        sources_per_split[folder] = srcs
        summary["splits"][folder] = {
            "images": len(imgs),
            "distinct_source_photos": len(srcs),
            "boxes_per_class": dict(box_count),
            "images_containing_class": dict(imgs_with_class),
            "images_without_boxes": empty,
            "images_missing_label_file": missing,
            "orphan_label_files": len(orphan_labels),
            "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()},
            "problems": len(split_problems),
        }
        problems += [(folder, f, i) for f, i in split_problems]

        # visual check: draw ground-truth boxes on random images
        sdir = out / f"samples_{folder}"
        sdir.mkdir(exist_ok=True)
        for p in random.sample(list(all_boxes), min(args.samples, len(all_boxes))):
            draw_boxes(p, all_boxes[p], names, sdir / p.name)

        print(f"\n[{folder}] {len(imgs)} images ({len(srcs)} distinct source photos)")
        print(f"  boxes per class: {dict(box_count)}")
        print(f"  images w/o boxes: {empty}, missing labels: {missing}, "
              f"orphan labels: {len(orphan_labels)}, problems: {len(split_problems)}")

    # leakage between splits (augmented copies of the same source photo)
    leak = {}
    sp = sources_per_split
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        if a in sp and b in sp:
            shared = sorted(sp[a] & sp[b])
            leak[f"{a}&{b}"] = len(shared)
            for s in shared:
                problems.append((f"{a}&{b}", s, "same source photo in two splits"))
    summary["source_photos_shared_between_splits"] = leak

    # exact duplicate files
    dups = [v for v in hashes.values() if len(v) > 1]
    summary["exact_duplicate_groups"] = len(dups)
    for group in dups:
        problems.append(("dup", " | ".join(f"{s}/{n}" for s, n in group), "identical image files"))

    total_imgs = sum(s["images"] for s in summary["splits"].values())
    if total_imgs:
        summary["split_ratio_percent"] = {
            k: round(100 * v["images"] / total_imgs, 1) for k, v in summary["splits"].items()}
    summary["total_images"] = total_imgs
    summary["total_problems"] = len(problems)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(out / "problems.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "issue"])
        w.writerows(problems)

    print(f"\nTotal images: {total_imgs}  split %: {summary.get('split_ratio_percent')}")
    print(f"Source photos shared between splits: {leak}")
    print(f"Exact duplicate groups: {len(dups)}")
    print(f"Total problems: {len(problems)}  -> see {out/'problems.csv'}")
    print(f"Review the drawn samples in {out}/samples_*/ before training.")


if __name__ == "__main__":
    main()
