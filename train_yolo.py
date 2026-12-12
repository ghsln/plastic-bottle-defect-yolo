# Step 2 - Fine-tune a pretrained YOLO model on the plastic bottle dataset

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n.pt", help="COCO-pretrained weights")
    ap.add_argument("--name", default="yolov8n")
    ap.add_argument("--project", default="runs_yolo")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20, help="stop if val mAP stalls")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val-only", action="store_true",
                    help="skip training; only re-check best.pt on the validation set")
    args = ap.parse_args()

    args.project = str(Path(args.project).resolve())
    run_dir = Path(args.project) / args.name

    if args.val_only:
        if not (run_dir / "weights" / "best.pt").exists():
            raise SystemExit(f"Not found: {run_dir / 'weights' / 'best.pt'} (check --project/--name)")
    elif args.resume:
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.model)          # downloads the COCO-pretrained weights
        model.train(
            data=args.data,
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            project=args.project,
            name=args.name,
            exist_ok=True,
            plots=True,
            # augmentation
            fliplr=0.5,      # left-right flip
            flipud=0.0,      # no upside-down bottles
            degrees=0.0,     # no extra rotation (dataset already has +-15 deg copies)
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,   # lighting / colour changes
        )

    # re-check the best checkpoint on the VALIDATION set and save the numbers
    best = YOLO(str(run_dir / "weights" / "best.pt"))
    m = best.val(data=args.data, split="val", imgsz=args.imgsz, plots=True,
                 project=args.project, name=f"{args.name}_val", exist_ok=True)

    names = m.names
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[names[int(c)]] = {
            "precision": round(float(m.box.p[i]), 4),
            "recall": round(float(m.box.r[i]), 4),
            "mAP50": round(float(m.box.ap50[i]), 4),
            "mAP50-95": round(float(m.box.ap[i]), 4),
        }
    summary = {
        "model": args.model, "run": args.name, "split": "val",
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50-95": round(float(m.box.map), 4),
        "per_class": per_class,
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
    }
    (run_dir / "val_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Validation results (best.pt) ===")
    print(f"All classes  P={summary['precision']:.3f}  R={summary['recall']:.3f}  "
          f"mAP50={summary['mAP50']:.3f}  mAP50-95={summary['mAP50-95']:.3f}")
    for k, v in per_class.items():
        print(f"{k:<11}  P={v['precision']:.3f}  R={v['recall']:.3f}  "
              f"mAP50={v['mAP50']:.3f}  mAP50-95={v['mAP50-95']:.3f}")
    print(f"Speed (ms/image): {summary['speed_ms_per_image']}")
    print(f"\nBest model: {run_dir/'weights'/'best.pt'}")


if __name__ == "__main__":
    main()
