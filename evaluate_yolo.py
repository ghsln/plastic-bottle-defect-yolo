"""
Step 4b - Detailed evaluation of the YOLO model alone (main topic of the project)
Project: Application of YOLO for Plastic Bottle Detection and Classification
         as Defective or Intact (Smart Manufacturing IN317, Group 2)

This looks at YOLO as a DETECTOR, not only as a classifier:
  1. Standard detection metrics per class: precision, recall, mAP50, mAP50-95
     (+ Ultralytics PR / F1 / P / R curves and detection confusion matrix)
  2. Per-image outcome of YOLO's top box vs the labelled box:
       correct      right class and IoU >= 0.5
       wrong class  box in the right place, wrong label
       poor box     right class but IoU < 0.5
       missed       no box above the confidence threshold
     plus extra boxes (every image has exactly one bottle, so any 2nd box is extra)
  3. Box quality: IoU distribution of the top box vs the labelled box
  4. Confidence threshold sweep: how accuracy, Defect recall / precision and missed
     bottles change with --conf (pick a threshold on VALIDATION, not on test)
  5. Speed breakdown (preprocess / inference / postprocess, FPS) and model size
  6. Training curves copied from the training run, for the report

The models are not changed here, so this can be run on the test set after step 4
without affecting the fairness of the test result.

Usage (from the project folder):
    python evaluate_yolo.py --data data/dataset_602020/data.yaml                  # test set
    python evaluate_yolo.py --data ... --split valid --out reports/yolo_valid       # validation

Outputs (default: reports/yolo_test/):
    summary.md / summary.json        all numbers
    outcomes.png                     bar chart of per-image outcomes per class
    iou_hist.png                     IoU of YOLO's top box vs the labelled box
    threshold_sweep.png / .csv       metrics vs confidence threshold
    examples.png / errors.png        images with labelled box (dashed) and YOLO's box
    per_image.csv                    every image: true, predicted, confidence, IoU, outcome
    training_results.png             training curves (copied from the training run)
    ultralytics/                     Ultralytics curves and confusion matrix
"""
import argparse
import csv
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from evaluate import find_yolo_weights
from train_cnn import read_split

OUTCOMES = ["correct", "wrong class", "poor box", "missed"]
OUT_COLORS = {"correct": "tab:green", "wrong class": "tab:red", "poor box": "tab:orange",
              "missed": "tab:gray"}


def gt_box(img_path, w, h):
    """Labelled box of the (single) bottle, in pixels: (class, [x1, y1, x2, y2])."""
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    c, xc, yc, bw, bh = lbl.read_text().split()[:5]
    xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
    return int(c), [xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def outcome_at(dets, true_cls, gt, conf):
    """Outcome of the top box among detections with confidence >= conf."""
    kept = [d for d in dets if d["conf"] >= conf]
    if not kept:
        return "missed", None, 0
    top = kept[0]                                   # dets are sorted by confidence
    i = iou(top["box"], gt)
    if top["cls"] != true_cls:
        res = "wrong class"
    elif i < 0.5:
        res = "poor box"
    else:
        res = "correct"
    return res, top, len(kept) - 1


def image_metrics(rows, names, conf):
    """Image-level accuracy and per-class precision/recall at a threshold."""
    n = len(rows)
    res = [outcome_at(r["dets"], r["true"], r["gt"], conf) for r in rows]
    correct = sum(o == "correct" for o, _, _ in res)
    out = {"conf": conf, "accuracy": correct / n,
           "missed": sum(o == "missed" for o, _, _ in res),
           "extra_boxes": sum(e for _, _, e in res)}
    for k, name in enumerate(names):
        tp = sum(1 for r, (o, _, _) in zip(rows, res) if r["true"] == k and o == "correct")
        pred_k = sum(1 for o, top, _ in res if top is not None and top["cls"] == k)
        true_k = sum(1 for r in rows if r["true"] == k)
        out[f"{name}_precision"] = tp / pred_k if pred_k else 0.0
        out[f"{name}_recall"] = tp / true_k if true_k else 0.0
    return out


# ---------------------------------------------------------------- plots
def plot_outcomes(rows, names, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    groups = names + ["All"]
    bottom = np.zeros(len(groups))
    for o in OUTCOMES:
        vals = np.array([sum(1 for r in rows if r["outcome"] == o and (g == "All" or names[r["true"]] == g))
                         for g in groups])
        bars = ax.bar(groups, vals, bottom=bottom, color=OUT_COLORS[o], label=o)
        for b, v, s in zip(bars, vals, bottom):
            if v >= 3:
                ax.text(b.get_x() + b.get_width() / 2, s + v / 2, str(v), ha="center", va="center",
                        color="white", fontsize=10)
        bottom += vals
    ax.set_ylabel("images"); ax.set_title("YOLO per-image outcome (top box)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_iou(rows, names, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    for k, name in enumerate(names):
        vals = [r["iou"] for r in rows if r["true"] == k and r["top"] is not None]
        ax.hist(vals, bins=bins, alpha=0.65, label=f"{name} (mean {np.mean(vals):.3f})" if vals else name)
    ax.axvline(0.5, color="k", ls="--", lw=1); ax.text(0.505, ax.get_ylim()[1] * 0.9, "IoU 0.5", fontsize=8)
    ax.set_xlabel("IoU of YOLO's top box with the labelled box"); ax.set_ylabel("images")
    ax.set_title("Box quality"); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_sweep(sweep, names, conf, out):
    import matplotlib.pyplot as plt
    c = [s["conf"] for s in sweep]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(c, [s["accuracy"] for s in sweep], lw=2.2, label="accuracy (correct class + box)")
    for name in names:
        ax.plot(c, [s[f"{name}_recall"] for s in sweep], label=f"{name} recall")
        ax.plot(c, [s[f"{name}_precision"] for s in sweep], ls="--", label=f"{name} precision")
    ax.axvline(conf, color="k", ls=":", lw=1); ax.text(conf + 0.01, 0.5, f"used: {conf}", fontsize=8, rotation=90)
    ax.set_xlabel("confidence threshold"); ax.set_ylabel("score"); ax.set_ylim(0, 1.03)
    ax2 = ax.twinx()
    ax2.bar(c, [s["missed"] for s in sweep], width=0.03, color="gray", alpha=0.3, label="missed bottles")
    ax2.set_ylabel("missed bottles")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", bbox_to_anchor=(1.12, 1), frameon=False)
    ax.set_title("Effect of the confidence threshold"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_images(rows, names, out, title, cols=4):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    cols = min(cols, len(rows))
    r = math.ceil(len(rows) / cols)
    fig, axes = plt.subplots(r, cols, figsize=(cols * 3.6, r * 4.4), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        ax.imshow(Image.open(row["path"]).convert("RGB"))
        x1, y1, x2, y2 = row["gt"]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.5,
                                       ls="--", edgecolor="deepskyblue"))
        if row["top"] is not None:
            x1, y1, x2, y2 = row["top"]["box"]
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2,
                                           edgecolor=OUT_COLORS[row["outcome"]]))
            pred = f"{names[row['top']['cls']]} ({row['top']['conf']:.2f}), IoU {row['iou']:.2f}"
        else:
            pred = "no box"
        ax.set_title(f"True: {names[row['true']]}\nYOLO: {pred}\n{row['outcome'].upper()}", fontsize=8.5)
    fig.suptitle(title + "   (dashed blue = labelled box)")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=120); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--yolo", default=None, help="YOLO best.pt (default: auto-find yolov8n run)")
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--out", default=None, help="default: reports/yolo_<split>")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold for the results")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    out = Path(args.out or f"reports/yolo_{args.split}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = find_yolo_weights(args.yolo)
    items, names = read_split(args.data, args.split)
    print(f"Split: {args.split} ({len(items)} images) | YOLO: {weights} | {device}")

    model = YOLO(str(weights))

    # 1. standard detection metrics (Ultralytics), at its usual low threshold for mAP
    det = model.val(data=args.data, split="val" if args.split == "valid" else "test",
                    imgsz=args.imgsz, device=device, plots=True, verbose=False,
                    project=str(out), name="ultralytics", exist_ok=True)
    detection = {"all": {"precision": float(det.box.mp), "recall": float(det.box.mr),
                         "mAP50": float(det.box.map50), "mAP50-95": float(det.box.map)}}
    for i, c in enumerate(det.box.ap_class_index):
        detection[names[int(c)]] = {"precision": float(det.box.p[i]), "recall": float(det.box.r[i]),
                                    "mAP50": float(det.box.ap50[i]), "mAP50-95": float(det.box.ap[i])}

    # 2. predictions once at a very low threshold; every threshold is applied afterwards
    model.predict(str(items[0][0]), conf=0.001, imgsz=args.imgsz, device=device, verbose=False)
    rows, speed = [], {"preprocess": [], "inference": [], "postprocess": []}
    for path, true_cls in items:
        r = model.predict(str(path), conf=0.001, imgsz=args.imgsz, device=device, verbose=False)[0]
        for k in speed:
            speed[k].append(r.speed[k])
        h, w = r.orig_shape
        c_lbl, gt = gt_box(path, w, h)
        assert c_lbl == true_cls
        order = r.boxes.conf.argsort(descending=True).tolist() if len(r.boxes) else []
        dets = [{"cls": int(r.boxes.cls[j]), "conf": float(r.boxes.conf[j]),
                 "box": [float(v) for v in r.boxes.xyxy[j].tolist()]} for j in order]
        rows.append({"path": path, "true": true_cls, "gt": gt, "dets": dets})

    for row in rows:
        o, top, extra = outcome_at(row["dets"], row["true"], row["gt"], args.conf)
        row.update(outcome=o, top=top, extra=extra, iou=iou(top["box"], row["gt"]) if top else 0.0)

    # 3-4. image-level results and threshold sweep
    at_conf = image_metrics(rows, names, args.conf)
    sweep = [image_metrics(rows, names, round(c, 2)) for c in np.arange(0.05, 0.96, 0.05)]
    counts = {g: {o: sum(1 for r in rows if r["outcome"] == o and (g == "All" or names[r["true"]] == g))
                  for o in OUTCOMES} for g in names + ["All"]}
    ious = [r["iou"] for r in rows if r["top"] is not None]

    # 5. speed and size
    ms = {k: float(np.mean(v)) for k, v in speed.items()}
    total = sum(ms.values())
    n_par = sum(p.numel() for p in model.model.parameters())

    # 6. training curves
    train_dir = weights.parent.parent if weights.parent.name == "weights" else None
    training = {}
    if train_dir and (train_dir / "results.png").exists():
        shutil.copy2(train_dir / "results.png", out / "training_results.png")
    if train_dir and (train_dir / "results.csv").exists():
        with open(train_dir / "results.csv") as f:
            tr = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]
        fit = [0.1 * float(t["metrics/mAP50(B)"]) + 0.9 * float(t["metrics/mAP50-95(B)"]) for t in tr]
        b = int(np.argmax(fit))
        training = {"epochs_run": len(tr), "best_epoch": int(float(tr[b]["epoch"])),
                    "training_time_min": round(float(tr[-1]["time"]) / 60, 1)}

    # ---- save
    r4 = lambda v: round(float(v), 4)
    summary = {
        "split": args.split, "images": len(items), "weights": str(weights), "conf": args.conf,
        "detection_metrics": {k: {m: r4(v) for m, v in d.items()} for k, d in detection.items()},
        "image_level_at_conf": {k: (r4(v) if isinstance(v, float) else v) for k, v in at_conf.items()},
        "outcomes": counts,
        "iou_top_box": {"mean": r4(np.mean(ious)) if ious else None,
                        "median": r4(np.median(ious)) if ious else None,
                        "share_ge_0.5": r4(np.mean([i >= 0.5 for i in ious])) if ious else None,
                        "share_ge_0.75": r4(np.mean([i >= 0.75 for i in ious])) if ious else None},
        "speed_ms_per_image": {**{k: round(v, 2) for k, v in ms.items()}, "total": round(total, 2),
                               "fps": round(1000 / total, 1)},
        "model": {"parameters_M": round(n_par / 1e6, 2),
                  "file_MB": round(weights.stat().st_size / 2 ** 20, 1)},
        "training": training,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    with open(out / "threshold_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()} for s in sweep])

    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "pred", "conf", "iou", "outcome", "extra_boxes"])
        for r in rows:
            w.writerow([r["path"].name, names[r["true"]],
                        names[r["top"]["cls"]] if r["top"] else "no box",
                        f"{r['top']['conf']:.3f}" if r["top"] else "", f"{r['iou']:.3f}",
                        r["outcome"], r["extra"]])

    plot_outcomes(rows, names, out / "outcomes.png")
    plot_iou(rows, names, out / "iou_hist.png")
    plot_sweep(sweep, names, args.conf, out / "threshold_sweep.png")
    rng = random.Random(args.seed)
    plot_images(rng.sample(rows, min(8, len(rows))), names, out / "examples.png",
                f"Example {args.split} images")
    errors = [r for r in rows if r["outcome"] != "correct"]
    if errors:
        plot_images(errors[:24], names, out / "errors.png", f"YOLO errors ({len(errors)})")
    elif (out / "errors.png").exists():
        (out / "errors.png").unlink()

    # ---- markdown summary
    D = summary["detection_metrics"]
    md = [f"# YOLO evaluation on the {args.split} set ({len(items)} images)", "",
          "## Detection metrics", "",
          "| Class | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    for k in names + ["all"]:
        md.append(f"| {k} | {D[k]['precision']:.3f} | {D[k]['recall']:.3f} | "
                  f"{D[k]['mAP50']:.3f} | {D[k]['mAP50-95']:.3f} |")
    md += ["", f"## Per-image outcome (top box, conf >= {args.conf})", "",
           "| Class | " + " | ".join(OUTCOMES) + " |", "|---" * (len(OUTCOMES) + 1) + "|"]
    for g in names + ["All"]:
        md.append(f"| {g} | " + " | ".join(str(counts[g][o]) for o in OUTCOMES) + " |")
    a = summary["image_level_at_conf"]
    md += ["", f"Accuracy (right class and IoU >= 0.5): **{a['accuracy']:.3f}**. "
           + ", ".join(f"{n} precision {a[f'{n}_precision']:.3f} / recall {a[f'{n}_recall']:.3f}" for n in names)
           + f". Extra boxes: {a['extra_boxes']}.", "",
           "## Box quality", "",
           f"IoU of the top box with the labelled box: mean {summary['iou_top_box']['mean']}, "
           f"median {summary['iou_top_box']['median']}; "
           f"{summary['iou_top_box']['share_ge_0.75'] * 100:.0f}% of boxes have IoU >= 0.75.", "",
           "## Speed and size", "",
           f"{ms['preprocess']:.1f} ms preprocess + {ms['inference']:.1f} ms inference + "
           f"{ms['postprocess']:.1f} ms postprocess = **{total:.1f} ms/image ({1000 / total:.0f} FPS)** "
           f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}, batch 1. "
           f"{n_par / 1e6:.2f} M parameters, {summary['model']['file_MB']} MB.", ""]
    if training:
        md += [f"Training: {training['epochs_run']} epochs ({training['training_time_min']} min), "
               f"best epoch {training['best_epoch']}.", ""]
    md += ["Threshold sweep: see threshold_sweep.png / .csv "
           "(choose a threshold on the validation set, not on test)."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md[2:]))
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
