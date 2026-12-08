"""
Step 4 - Final, one-time comparison of YOLO and the CNN on the TEST set
Project: Application of YOLO for Plastic Bottle Detection and Classification
         as Defective or Intact (Smart Manufacturing IN317, Group 2)

How the two models are compared on the same test bottles:
  - CNN: one label per image (Defect / Intact).
  - YOLO: the class of its highest-confidence box in the image. If YOLO finds no bottle
    above --conf, the image counts as WRONG ("No detection").
  Both get the same accuracy, precision, recall and F1 (per class and macro average).

Extras:
  - 95% bootstrap confidence intervals (2000 resamples of the test images)
  - McNemar's exact test: do the two models differ significantly on the same images?
  - YOLO detection metrics on the test set (mAP50, mAP50-95)
  - speed (ms/image, GPU, batch 1) and model size

Usage (from the project folder):
    python evaluate.py --data data/dataset_602020/data.yaml
    python evaluate.py --data ... --split valid --out reports/val_comparison   # dry run, no test set

Outputs (default: reports/test_comparison/):
    comparison.md / .csv / .json   the results table (+ CIs, McNemar, mAP, speed, size)
    confusion_matrices.png         both models side by side
    metrics_bar.png                grouped bar chart with 95% CI error bars
    examples.png                   random test images with both models' predictions
    errors.png                     every image at least one model got wrong
    per_image_predictions.csv      every test image: true class, YOLO and CNN predictions
    yolo_detection/                Ultralytics test-set plots (PR curves, etc.)
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from train_cnn import build_model, make_transforms, read_split

NO_DET = "No detection"


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred, names):
    """y_pred may contain -1 (= no detection), which is always wrong."""
    n = len(names)
    cm = np.zeros((n, n + 1), dtype=int)          # rows = true, cols = predicted (+ no detection)
    for t, p in zip(y_true, y_pred):
        cm[t, p if p >= 0 else n] += 1
    per_class = {}
    for i, name in enumerate(names):
        tp = cm[i, i]
        pred_i = cm[:, i].sum()
        true_i = cm[i, :].sum()
        prec = tp / pred_i if pred_i else 0.0
        rec = tp / true_i if true_i else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": float(prec), "recall": float(rec), "f1": float(f1),
                           "support": int(true_i)}
    return {
        "accuracy": float(np.trace(cm[:, :n]) / cm.sum()),
        "macro_precision": float(np.mean([v["precision"] for v in per_class.values()])),
        "macro_recall": float(np.mean([v["recall"] for v in per_class.values()])),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "per_class": per_class,
        "no_detection": int(cm[:, n].sum()),
        "cm": cm,
    }


def headline(m, names):
    """The numbers shown in the table and bar chart."""
    d = {"accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
         "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"]}
    for c in names:
        d[f"{c}_recall"] = m["per_class"][c]["recall"]
    return d


def bootstrap_ci(y_true, y_pred, names, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        samples.append(headline(metrics(y_true[idx], y_pred[idx], names), names))
    return {k: [float(np.percentile([s[k] for s in samples], 2.5)),
                float(np.percentile([s[k] for s in samples], 97.5))] for k in samples[0]}


def mcnemar_exact(correct_a, correct_b):
    """Two-sided exact McNemar test on paired correct/incorrect outcomes."""
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)   # only A right
    c = sum(1 for a, cc in zip(correct_a, correct_b) if not a and cc)  # only B right
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    return {"only_yolo_correct": b, "only_cnn_correct": c, "p_value": p,
            "significant_at_0.05": p < 0.05}


def n_params(module):
    return int(sum(p.numel() for p in module.parameters()))


# ---------------------------------------------------------------- predictions
def run_yolo(weights, items, conf, imgsz, device):
    model = YOLO(str(weights))
    preds, confs, boxes, inf_ms = [], [], [], []
    model.predict(str(items[0][0]), conf=conf, imgsz=imgsz, device=device, verbose=False)  # warm-up
    for path, _ in items:
        r = model.predict(str(path), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        inf_ms.append(r.speed["inference"])
        if len(r.boxes):
            k = int(r.boxes.conf.argmax())
            preds.append(int(r.boxes.cls[k])); confs.append(float(r.boxes.conf[k]))
            boxes.append([float(v) for v in r.boxes.xyxy[k].tolist()])
        else:
            preds.append(-1); confs.append(0.0); boxes.append(None)
    return model, preds, confs, boxes, float(np.mean(inf_ms))


@torch.no_grad()
def run_cnn(weights, items, device):
    ckpt = torch.load(weights, map_location=device)
    model = build_model(ckpt["arch"], len(ckpt["names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    _, tf = make_transforms(ckpt["imgsz"])
    preds, confs, inf_ms = [], [], []
    model(tf(Image.open(items[0][0]).convert("RGB")).unsqueeze(0).to(device))   # warm-up
    for path, _ in items:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        prob = model(x).softmax(1)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        inf_ms.append((time.perf_counter() - t) * 1000)
        preds.append(int(prob.argmax())); confs.append(float(prob.max()))
    return model, ckpt, preds, confs, float(np.mean(inf_ms))


# ---------------------------------------------------------------- plots
def plot_confusion(cm_yolo, cm_cnn, names, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, cm, title, cols in [(axes[0], cm_yolo, "YOLOv8", names + [NO_DET]),
                                (axes[1], cm_cnn[:, :len(names)], "CNN", names)]:
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_bars(h_yolo, h_cnn, ci_yolo, ci_cnn, labels, out, split):
    import matplotlib.pyplot as plt
    keys = list(h_yolo)
    x = np.arange(len(keys)); w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for off, h, ci, lab in [(-w / 2, h_yolo, ci_yolo, labels[0]), (w / 2, h_cnn, ci_cnn, labels[1])]:
        vals = np.array([h[k] for k in keys])
        err = np.array([[vals[i] - ci[k][0], ci[k][1] - vals[i]] for i, k in enumerate(keys)]).T
        bars = ax.bar(x + off, vals, w, yerr=np.clip(err, 0, None), capsize=3, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{v:.3f}", ha="center", va="bottom",
                    rotation=90, color="white", fontsize=9)
    ax.set_xticks(x, [k.replace("_", " ") for k in keys])
    ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"{split.capitalize()} set: YOLO vs CNN (error bars = 95% bootstrap CI)", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_images(rows, names, out, title, cols=4):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    n = len(rows)
    cols = min(cols, n)
    r = math.ceil(n / cols)
    fig, axes = plt.subplots(r, cols, figsize=(cols * 3.6, r * 4.7), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        ax.imshow(Image.open(row["path"]).convert("RGB"))
        if row["box"]:
            x1, y1, x2, y2 = row["box"]
            ok = row["yolo_correct"]
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2,
                                           edgecolor="lime" if ok else "red"))
        yl = names[row["yolo_pred"]] if row["yolo_pred"] >= 0 else NO_DET
        cl = names[row["cnn_pred"]]
        ax.set_title(f"True: {names[row['true']]}\n"
                     f"YOLO: {yl} ({row['yolo_conf']:.2f}) {'OK' if row['yolo_correct'] else 'WRONG'}\n"
                     f"CNN: {cl} ({row['cnn_conf']:.2f}) {'OK' if row['cnn_correct'] else 'WRONG'}",
                     fontsize=8.5)
    fig.suptitle(title); fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out, dpi=120); plt.close(fig)


# ---------------------------------------------------------------- main
def find_yolo_weights(arg):
    if arg:
        return Path(arg)
    for p in ["runs_yolo/yolov8n/weights/best.pt", "runs/detect/runs_yolo/yolov8n/weights/best.pt",
              "models/yolov8n_best.pt"]:                 # models/ = shared copy (e.g. from GitHub)
        if Path(p).exists():
            return Path(p)
    raise SystemExit("YOLO best.pt not found; pass --yolo <path>")


def find_cnn_weights(arg):
    if arg:
        return Path(arg)
    for p in ["runs_cnn/resnet18/best.pt", "models/resnet18_best.pt"]:
        if Path(p).exists():
            return Path(p)
    raise SystemExit("CNN best.pt not found; pass --cnn <path>")


def model_name(weights):
    """yolov8n from runs/.../yolov8n/weights/best.pt or from models/yolov8n_best.pt"""
    return weights.parent.parent.name if weights.parent.name == "weights" else weights.stem.replace("_best", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--yolo", default=None, help="YOLO best.pt (default: auto-find yolov8n run)")
    ap.add_argument("--cnn", default=None, help="CNN best.pt (default: auto-find resnet18 run)")
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--out", default="reports/test_comparison")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO image size")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo_w = find_yolo_weights(args.yolo)
    args.cnn = find_cnn_weights(args.cnn)
    items, names = read_split(args.data, args.split)
    y_true = [y for _, y in items]
    print(f"Split: {args.split} ({len(items)} images) | YOLO: {yolo_w} | CNN: {args.cnn} | {device}")

    # --- predictions
    yolo, y_yolo, c_yolo, boxes, ms_yolo = run_yolo(yolo_w, items, args.conf, args.imgsz, device)
    cnn, ckpt, y_cnn, c_cnn, ms_cnn = run_cnn(args.cnn, items, device)
    labels = [f"YOLOv8 ({model_name(yolo_w)})", f"CNN ({ckpt['arch']})"]

    # --- metrics
    m_yolo, m_cnn = metrics(y_true, y_yolo, names), metrics(y_true, y_cnn, names)
    h_yolo, h_cnn = headline(m_yolo, names), headline(m_cnn, names)
    ci_yolo = bootstrap_ci(y_true, y_yolo, names, seed=args.seed)
    ci_cnn = bootstrap_ci(y_true, y_cnn, names, seed=args.seed)
    ok_yolo = [p == t for p, t in zip(y_yolo, y_true)]
    ok_cnn = [p == t for p, t in zip(y_cnn, y_true)]
    mcn = mcnemar_exact(ok_yolo, ok_cnn)

    # --- YOLO detection metrics on the same split
    det = yolo.val(data=args.data, split="val" if args.split == "valid" else "test",
                   imgsz=args.imgsz, device=device, plots=True, verbose=False,
                   project=str(out), name="yolo_detection", exist_ok=True)
    det_metrics = {"mAP50": float(det.box.map50), "mAP50-95": float(det.box.map),
                   "box_precision": float(det.box.mp), "box_recall": float(det.box.mr)}

    size = {
        labels[0]: {"parameters_M": round(n_params(yolo.model) / 1e6, 2),
                    "file_MB": round(yolo_w.stat().st_size / 2 ** 20, 1)},
        labels[1]: {"parameters_M": round(n_params(cnn) / 1e6, 2),
                    "file_MB": round(Path(args.cnn).stat().st_size / 2 ** 20, 1)},
    }
    speed = {labels[0]: round(ms_yolo, 2), labels[1]: round(ms_cnn, 2)}

    # --- save tables
    r4 = lambda v: round(v, 4)
    result = {"split": args.split, "images": len(items), "yolo_conf_threshold": args.conf,
              "how_yolo_is_scored": "class of the highest-confidence box; no box = wrong",
              "models": {}}
    for lab, m, h, ci in [(labels[0], m_yolo, h_yolo, ci_yolo), (labels[1], m_cnn, h_cnn, ci_cnn)]:
        result["models"][lab] = {
            **{k: r4(v) for k, v in h.items()},
            "ci95": {k: [r4(a), r4(b)] for k, (a, b) in ci.items()},
            "per_class": {c: {k: r4(v) if isinstance(v, float) else v for k, v in d.items()}
                          for c, d in m["per_class"].items()},
            "no_detection": m["no_detection"],
            "confusion_matrix": {"rows_true": names,
                                 "cols_pred": names + ([NO_DET] if lab == labels[0] else []),
                                 "matrix": (m["cm"] if lab == labels[0] else m["cm"][:, :len(names)]).tolist()},
            "inference_ms_per_image": speed[lab], **size[lab],
        }
    result["models"][labels[0]]["detection"] = {k: r4(v) for k, v in det_metrics.items()}
    result["mcnemar"] = mcn
    (out / "comparison.json").write_text(json.dumps(result, indent=2))

    keys = list(h_yolo)
    with open(out / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + keys + [f"{k}_ci95" for k in keys] +
                   ["inference_ms", "parameters_M", "file_MB"])
        for lab, h, ci in [(labels[0], h_yolo, ci_yolo), (labels[1], h_cnn, ci_cnn)]:
            w.writerow([lab] + [r4(h[k]) for k in keys] +
                       [f"{ci[k][0]:.3f}-{ci[k][1]:.3f}" for k in keys] +
                       [speed[lab], size[lab]["parameters_M"], size[lab]["file_MB"]])

    md = [f"# YOLO vs CNN on the {args.split} set ({len(items)} images)", "",
          "| Model | Accuracy | Precision | Recall | F1 | " +
          " | ".join(f"{c} recall" for c in names) + " | ms/image | Params (M) |",
          "|---" * (7 + len(names)) + "|"]
    for lab, h, ci in [(labels[0], h_yolo, ci_yolo), (labels[1], h_cnn, ci_cnn)]:
        cells = [f"{h[k]:.3f} ({ci[k][0]:.3f}-{ci[k][1]:.3f})" for k in keys]
        md.append(f"| {lab} | " + " | ".join(cells) +
                  f" | {speed[lab]:.1f} | {size[lab]['parameters_M']} |")
    md += ["", "Precision, recall and F1 are macro averages over the two classes. "
           "Brackets: 95% bootstrap confidence interval.",
           f"YOLO is scored by the class of its highest-confidence box (conf >= {args.conf}); "
           f"images with no box count as wrong (here: {m_yolo['no_detection']}).", "",
           f"**McNemar's exact test:** only YOLO correct on {mcn['only_yolo_correct']} images, "
           f"only CNN correct on {mcn['only_cnn_correct']}; p = {mcn['p_value']:.3f} "
           f"({'significant' if mcn['significant_at_0.05'] else 'not significant'} at 0.05).", "",
           f"**YOLO detection ({args.split}):** mAP50 = {det_metrics['mAP50']:.3f}, "
           f"mAP50-95 = {det_metrics['mAP50-95']:.3f}"]
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # --- per-image table and figures
    rows = []
    for i, (path, t) in enumerate(items):
        rows.append({"path": path, "true": t, "yolo_pred": y_yolo[i], "yolo_conf": c_yolo[i],
                     "box": boxes[i], "cnn_pred": y_cnn[i], "cnn_conf": c_cnn[i],
                     "yolo_correct": ok_yolo[i], "cnn_correct": ok_cnn[i]})
    with open(out / "per_image_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "yolo_pred", "yolo_conf", "cnn_pred", "cnn_conf",
                    "yolo_correct", "cnn_correct"])
        for r in rows:
            w.writerow([r["path"].name, names[r["true"]],
                        names[r["yolo_pred"]] if r["yolo_pred"] >= 0 else NO_DET,
                        f"{r['yolo_conf']:.3f}", names[r["cnn_pred"]], f"{r['cnn_conf']:.3f}",
                        r["yolo_correct"], r["cnn_correct"]])

    plot_confusion(m_yolo["cm"], m_cnn["cm"], names, out / "confusion_matrices.png")
    plot_bars(h_yolo, h_cnn, ci_yolo, ci_cnn, labels, out / "metrics_bar.png", args.split)
    rng = random.Random(args.seed)
    plot_images(rng.sample(rows, min(8, len(rows))), names, out / "examples.png",
                f"Example {args.split} images")
    errors = [r for r in rows if not (r["yolo_correct"] and r["cnn_correct"])]
    if errors:
        plot_images(errors[:24], names, out / "errors.png",
                    f"Images at least one model got wrong ({len(errors)})")
    elif (out / "errors.png").exists():
        (out / "errors.png").unlink()

    # --- console summary
    print("\n" + "\n".join(md[2:4 + 2]))
    print(f"\nMcNemar p = {mcn['p_value']:.3f} | YOLO mAP50 = {det_metrics['mAP50']:.3f} "
          f"mAP50-95 = {det_metrics['mAP50-95']:.3f} | images wrong by either model: {len(errors)}")
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
