"""
Step 1b - Re-split the dataset to 60/20/20 by source photo and fix annotation issues
Project: Application of YOLO for Plastic Bottle Detection and Classification
         as Defective or Intact (Smart Manufacturing IN317, Group 2)

Why (proposal Section 5.1): the Roboflow split is 70/20/10 by source photo, so the test
set has only 34 bottles. The proposal plans a 60/20/20 split and says the existing split
is kept only if suitable, so we re-split, without ever separating copies of one photo.

What it does (the original dataset folder is NOT modified; a new folder is written):
  1. Fixes labels written as polygons (class + x1 y1 x2 y2 ...) by converting each
     polygon to the bounding box that encloses it.
  2. Removes exact duplicate image files inside train (keeps one of each).
  3. Keeps the validation set unchanged (already ~20% of source photos, all originals).
  4. Moves whole source-photo groups from train to test until test is ~20% of all
     source photos. Groups are chosen at random with a fixed seed, stratified by class.
     Each moved group contributes ONE copy to test (the other copies are dropped), so
     every test bottle is a different photo, like the original test set.
  5. Writes a new data.yaml with folder-relative paths (ready for YOLO training) and a
     manifest CSV recording where every image went, for the report.

Usage (from the project folder):
    python resplit.py --data data/roboflow_original/data.yaml --out data/dataset_602020
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def source_id(p: Path) -> str:
    return p.name.split(".rf.")[0]


def fix_label_text(text: str):
    """Return (fixed_text, n_polygons_converted, classes_in_file)."""
    out, n_poly, classes = [], 0, []
    for line in text.strip().splitlines():
        v = line.split()
        if not v:
            continue
        c = int(float(v[0]))
        nums = [float(x) for x in v[1:]]
        if len(nums) == 4:
            x, y, w, h = nums
        elif len(nums) >= 6 and len(nums) % 2 == 0:   # polygon -> enclosing box
            xs = [min(max(a, 0.0), 1.0) for a in nums[0::2]]
            ys = [min(max(a, 0.0), 1.0) for a in nums[1::2]]
            x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            n_poly += 1
        else:
            print(f"  WARNING: dropping unreadable label line: {line[:60]}")
            continue
        out.append(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        classes.append(c)
    return "\n".join(out) + ("\n" if out else ""), n_poly, classes


def load_split(root: Path, folder: str):
    """Return list of dicts: img path, fixed label text, classes, md5, source."""
    items, n_poly = [], 0
    for p in sorted((root / folder / "images").iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        lp = root / folder / "labels" / f"{p.stem}.txt"
        raw = lp.read_text() if lp.exists() else ""
        text, k, classes = fix_label_text(raw)
        n_poly += k
        items.append({"img": p, "label": text, "classes": classes,
                      "md5": hashlib.md5(p.read_bytes()).hexdigest(),
                      "source": source_id(p), "orig_split": folder})
    return items, n_poly


def group_class(items, names):
    cls = Counter(c for it in items for c in it["classes"])
    if not cls:
        return "none"
    return names[cls.most_common(1)[0][0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="original data.yaml")
    ap.add_argument("--out", default="data/dataset_602020")
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(args.data).resolve().parent
    cfg = yaml.safe_load(Path(args.data).read_text())
    names = cfg["names"]
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    splits, poly_fixed = {}, 0
    for folder in ("train", "valid", "test"):
        splits[folder], k = load_split(root, folder)
        poly_fixed += k
    print(f"Polygon labels converted to boxes: {poly_fixed}")

    # group train images by source photo, drop exact duplicates inside each group
    train_groups = defaultdict(list)
    dup_removed = 0
    for it in splits["train"]:
        g = train_groups[it["source"]]
        if any(o["md5"] == it["md5"] for o in g):
            dup_removed += 1
            continue
        g.append(it)
    print(f"Exact duplicates removed from train: {dup_removed}")

    n_valid = len({it["source"] for it in splits["valid"]})
    n_test0 = len({it["source"] for it in splits["test"]})
    total_sources = len(train_groups) + n_valid + n_test0
    target_test = round(args.test_frac * total_sources)
    n_move = max(0, target_test - n_test0)
    print(f"Source photos: train {len(train_groups)}, valid {n_valid}, test {n_test0} "
          f"(total {total_sources}); moving {n_move} groups train -> test")

    # stratified choice of groups to move (proportional to class share in train)
    by_class = defaultdict(list)
    for s, g in sorted(train_groups.items()):
        by_class[group_class(g, names)].append(s)
    n_groups = sum(len(v) for v in by_class.values())
    quota = {c: int(n_move * len(v) / n_groups) for c, v in by_class.items()}
    # hand out the rounding remainder to the largest classes
    for c in sorted(by_class, key=lambda c: -len(by_class[c]))[: n_move - sum(quota.values())]:
        quota[c] += 1
    moved = set()
    for c, srcs in by_class.items():
        moved.update(rng.sample(srcs, min(quota[c], len(srcs))))
    print(f"Groups moved per class: {dict(quota)}")

    # build the new split assignment
    assignment = []  # (item, new_split)
    for s, g in sorted(train_groups.items()):
        if s in moved:
            assignment.append((rng.choice(g), "test"))     # one copy only
        else:
            assignment += [(it, "train") for it in g]
    assignment += [(it, "valid") for it in splits["valid"]]
    assignment += [(it, "test") for it in splits["test"]]

    # write files
    for sp in ("train", "valid", "test"):
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for it, sp in assignment:
        shutil.copy2(it["img"], out / sp / "images" / it["img"].name)
        (out / sp / "labels" / f"{it['img'].stem}.txt").write_text(it["label"])
        rows.append([it["img"].name, it["source"], it["orig_split"], sp,
                     ";".join(names[c] for c in it["classes"])])

    # No 'path' key: YOLO then resolves train/val/test relative to this yaml's folder,
    # so the project folder can be moved or submitted without editing paths.
    new_yaml = {"train": "train/images", "val": "valid/images",
                "test": "test/images", "nc": len(names), "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(new_yaml, sort_keys=False))
    with open(out / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source_photo", "original_split", "new_split", "classes"])
        w.writerows(rows)

    # summary + safety checks
    summary = {"polygons_converted": poly_fixed, "duplicates_removed": dup_removed,
               "seed": args.seed, "splits": {}}
    src_by_split = defaultdict(set)
    for it, sp in assignment:
        src_by_split[sp].add(it["source"])
    for sp in ("train", "valid", "test"):
        its = [it for it, s in assignment if s == sp]
        boxes = Counter(names[c] for it in its for c in it["classes"])
        summary["splits"][sp] = {"images": len(its), "source_photos": len(src_by_split[sp]),
                                 "boxes_per_class": dict(boxes)}
    total_src = sum(len(v) for v in src_by_split.values())
    summary["source_photo_split_percent"] = {
        sp: round(100 * len(v) / total_src, 1) for sp, v in src_by_split.items()}
    overlaps = {f"{a}&{b}": len(src_by_split[a] & src_by_split[b])
                for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]}
    summary["source_photos_shared_between_splits"] = overlaps
    (out / "resplit_summary.json").write_text(json.dumps(summary, indent=2))

    for sp, d in summary["splits"].items():
        print(f"[{sp}] {d['images']} images, {d['source_photos']} source photos, "
              f"boxes {d['boxes_per_class']}")
    print(f"Split by source photo (%): {summary['source_photo_split_percent']}")
    print(f"Shared source photos between splits (must be 0): {overlaps}")
    assert all(v == 0 for v in overlaps.values()), "leak between splits!"
    print(f"\nNew dataset: {out}\nUse this for training: {out/'data.yaml'}")


if __name__ == "__main__":
    main()
