"""
Step 3 - Fine-tune an ImageNet-pretrained CNN classifier (baseline for YOLO)
Project: Application of YOLO for Plastic Bottle Detection and Classification
         as Defective or Intact (Smart Manufacturing IN317, Group 2)

What it does:
  - Classifies each WHOLE image as Defect or Intact (no cropping), so the CNN gets the
    same input as YOLO and has to cope with the background itself.
  - Uses the same 60/20/20 dataset as YOLO (data/dataset_602020), read-only.
    Each image's class is taken from its YOLO label file (every image has one bottle).
  - Same modest, label-preserving augmentation as YOLO: left-right flips and
    lighting/colour changes. No rotation, no up-down flips.
  - Trains on TRAIN, picks the best epoch on VALIDATION (highest macro F1).
  - The TEST set is NOT used here. It is evaluated once, at the end (step 4).

Usage (from the project folder, NVIDIA GPU recommended):
    python train_cnn.py --data data/dataset_602020/data.yaml
    python train_cnn.py --data ... --arch mobilenet_v3_small --name mobilenet   # other CNN

Outputs go to --project (default: runs_cnn):
    <project>/<name>/best.pt            best model on the validation set (use this later)
    <project>/<name>/results.csv/png    training curves (loss, accuracy, F1 per epoch)
    <project>/<name>/val_summary.json   validation accuracy, precision, recall, F1 per class
    <project>/<name>/confusion_matrix_val.png
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------- data
def read_split(data_yaml, split):
    """Return (list of (image_path, class_id), class_names) for one split."""
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    yaml_dir = Path(data_yaml).resolve().parent
    root = Path(cfg["path"]) if cfg.get("path") else yaml_dir
    if not root.is_absolute():
        root = yaml_dir / root
    key = {"train": "train", "valid": "val", "test": "test"}[split]
    img_dir = root / cfg[key]
    lbl_dir = img_dir.parent / "labels"
    names = cfg["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    items = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        lines = [l for l in (lbl_dir / f"{img.stem}.txt").read_text().splitlines() if l.strip()]
        classes = {int(l.split()[0]) for l in lines}
        if len(classes) != 1:
            raise ValueError(f"{img.name}: expected exactly one class, got {classes}")
        items.append((img, classes.pop()))
    return items, names


class BottleImages(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), y


def make_transforms(imgsz):
    train_tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.RandomHorizontalFlip(p=0.5),                      # left-right flip
        transforms.ColorJitter(brightness=0.4, saturation=0.5, hue=0.015),  # lighting / colour
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# ---------------------------------------------------------------- model
def build_model(arch, num_classes, pretrained=True):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"unknown --arch {arch}")
    return m


# ---------------------------------------------------------------- metrics
def classification_metrics(y_true, y_pred, names):
    """Accuracy, per-class precision/recall/F1, macro averages and confusion matrix."""
    n = len(names)
    cm = np.zeros((n, n), dtype=int)                 # rows = true, cols = predicted
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for i, name in enumerate(names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                           "f1": round(float(f1), 4), "support": int(cm[i, :].sum())}
    return {
        "accuracy": round(float(np.trace(cm) / cm.sum()), 4),
        "macro_precision": round(float(np.mean([v["precision"] for v in per_class.values()])), 4),
        "macro_recall": round(float(np.mean([v["recall"] for v in per_class.values()])), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "confusion_matrix": {"rows_true_cols_pred": names, "matrix": cm.tolist()},
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, loss_sum = [], [], 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += crit(out, y).item()
        ys += y.tolist()
        ps += out.argmax(1).tolist()
    return ys, ps, loss_sum / len(ys)


# ---------------------------------------------------------------- plots
def save_plots(rows, cm, names, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [r["train_loss"] for r in rows], label="train")
    ax[0].plot(ep, [r["val_loss"] for r in rows], label="val")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(ep, [r["train_acc"] for r in rows], label="train")
    ax[1].plot(ep, [r["val_acc"] for r in rows], label="val")
    ax[1].set_title("Accuracy"); ax[1].legend()
    ax[2].plot(ep, [r["val_macro_f1"] for r in rows], label="val macro F1")
    ax[2].set_title("Validation macro F1"); ax[2].legend()
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "results.png", dpi=150); plt.close(fig)

    cm = np.array(cm)
    fig, a = plt.subplots(figsize=(4.5, 4))
    a.imshow(cm, cmap="Blues")
    a.set_xticks(range(len(names)), names); a.set_yticks(range(len(names)), names)
    a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title("Confusion matrix (val)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            a.text(j, i, cm[i, j], ha="center", va="center",
                   color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix_val.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="resnet18",
                    choices=["resnet18", "resnet50", "mobilenet_v3_small"])
    ap.add_argument("--name", default=None, help="run name (default: --arch)")
    ap.add_argument("--project", default="runs_cnn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=10, help="stop if val macro F1 stalls")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    out_dir = Path(args.project).resolve() / (args.name or args.arch)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_items, names = read_split(args.data, "train")
    val_items, _ = read_split(args.data, "valid")
    print(f"Classes: {names} | train {len(train_items)} images, val {len(val_items)} images | {device}")

    train_tf, eval_tf = make_transforms(args.imgsz)
    g = torch.Generator(); g.manual_seed(args.seed)
    train_dl = DataLoader(BottleImages(train_items, train_tf), batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, generator=g, pin_memory=True)
    val_dl = DataLoader(BottleImages(val_items, eval_tf), batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = build_model(args.arch, len(names)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    rows, best_f1, best_epoch, best_val_loss = [], -1.0, 0, float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        sched.step()

        ys, ps, val_loss = predict(model, val_dl, device)
        m = classification_metrics(ys, ps, names)
        row = {"epoch": epoch, "time": round(time.time() - t0, 1),
               "train_loss": round(loss_sum / seen, 4), "train_acc": round(correct / seen, 4),
               "val_loss": round(val_loss, 4), "val_acc": m["accuracy"],
               "val_macro_f1": m["macro_f1"], "lr": opt.param_groups[0]["lr"]}
        rows.append(row)

        # best = highest val macro F1; ties broken by lower val loss
        improved = m["macro_f1"] > best_f1 or (m["macro_f1"] == best_f1 and val_loss < best_val_loss)
        if improved:
            best_f1, best_epoch, best_val_loss = m["macro_f1"], epoch, val_loss
            torch.save({"arch": args.arch, "names": names, "imgsz": args.imgsz,
                        "epoch": epoch, "state_dict": model.state_dict()}, out_dir / "best.pt")
        print(f"epoch {epoch:3d}/{args.epochs}  train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f}"
              f"  |  val loss {val_loss:.4f} acc {m['accuracy']:.3f} F1 {m['macro_f1']:.3f}"
              f"{'  *best*' if improved else ''}")

        with open(out_dir / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(rows)

        if epoch - best_epoch >= args.patience:
            print(f"Early stop: no val macro F1 improvement for {args.patience} epochs.")
            break

    # Re-check the best checkpoint on the VALIDATION set and save the numbers
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    ys, ps, val_loss = predict(model, val_dl, device)
    m = classification_metrics(ys, ps, names)

    x = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 50 * 1000

    summary = {"model": args.arch, "pretrained": "ImageNet", "run": out_dir.name, "split": "val",
               "input": f"whole image resized to {args.imgsz}x{args.imgsz}",
               "best_epoch": ckpt["epoch"], "epochs_run": len(rows),
               "val_loss": round(val_loss, 4), **m,
               "inference_ms_per_image": round(ms, 2)}
    (out_dir / "val_summary.json").write_text(json.dumps(summary, indent=2))
    save_plots(rows, m["confusion_matrix"]["matrix"], names, out_dir)

    print("\n=== Validation results (best.pt) ===")
    print(f"Best epoch {ckpt['epoch']}  Accuracy={m['accuracy']:.3f}  macro P={m['macro_precision']:.3f}"
          f"  R={m['macro_recall']:.3f}  F1={m['macro_f1']:.3f}")
    for k, v in m["per_class"].items():
        print(f"{k:<11}  P={v['precision']:.3f}  R={v['recall']:.3f}  F1={v['f1']:.3f}  (n={v['support']})")
    print(f"Inference: {ms:.2f} ms/image")
    print(f"\nBest model: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
