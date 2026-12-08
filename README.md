# YOLO-Based Plastic Bottle Defect Detection (Defect / Intact)

Smart Manufacturing (IN317), Group 2, Department of Informatics, Yuan Ze University.

A COCO-pretrained YOLOv8 model is fine-tuned on the Roboflow *Plastic Bottle Defect
Detection* dataset (v1, CC BY 4.0) to detect bottles and classify each one as **Defect** or
**Intact**. It is compared with an ImageNet-pretrained CNN classifier on the same test bottles
(accuracy, precision, recall, F1).

## Folder layout

```
PBD_project/
├── data/
│   ├── roboflow_original/     Roboflow export (YOLOv8 format): data.yaml, train/, valid/, test/
│   └── dataset_602020/        created by step1b (60/20/20 split by source photo)
├── models/                    trained models used in the report (shared in the repository)
├── reports/                   dataset checks (step 1) and test results (step 4)
├── runs/detect/runs_yolo/     YOLO training run (step 2): settings, curves, logs (weights in models/)
├── runs_cnn/                  CNN training run (step 3): curves, logs (weights in models/)
├── dataset_check.py
├── resplit.py
├── train_yolo.py
├── train_cnn.py
├── evaluate.py
├── evaluate_yolo.py
└── requirements.txt
```

Dataset: https://universe.roboflow.com/plastic-bottles-defect/plastic-bottle-defect-detection/dataset/1
(Roboflow *Plastic Bottle Defect Detection* v1, CC BY 4.0). Both the original export
(`data/roboflow_original/`) and our 60/20/20 split (`data/dataset_602020/`) are included in
this repository, so no download is needed.

## Setup (Windows, NVIDIA GPU)

```
python -m venv .venv
.venv\Scripts\activate
# 1) PyTorch with CUDA: use the command from https://pytorch.org/get-started/locally/
# 2) the rest:
pip install -r requirements.txt
```

## Trained models

`models/` holds the exact models behind the results in `reports/`:

- `yolov8n_best.pt` - YOLOv8n, 100 epochs (best validation epoch)
- `resnet18_best.pt` - ResNet18 classifier, 30 epochs (best validation epoch 28)

`evaluate.py` and `evaluate_yolo.py` use them automatically when no training run is found,
so after cloning you can skip steps 1-3 and go straight to step 4. (If you train your own models, those are used instead; `--yolo` and `--cnn`
choose a model explicitly.)

## Run order

```
# Step 1: check the original dataset
python dataset_check.py --data data/roboflow_original/data.yaml --out reports/check_original

# Step 1b: re-split to 60/20/20 by source photo (fixed seed), fix polygon labels, drop duplicates
python resplit.py --data data/roboflow_original/data.yaml --out data/dataset_602020
python dataset_check.py --data data/dataset_602020/data.yaml --out reports/check_602020

# Step 2: fine-tune pretrained YOLOv8n (train + validation only; test set untouched)
python train_yolo.py --data data/dataset_602020/data.yaml --batch 8

# Step 3: fine-tune ImageNet-pretrained ResNet18 on whole images (same split; test set untouched)
python train_cnn.py --data data/dataset_602020/data.yaml

# Step 4: one-time comparison of YOLO and the CNN on the test set -> reports/test_comparison/
python evaluate.py --data data/dataset_602020/data.yaml

# Step 4b: detailed YOLO-only evaluation (detection metrics, box quality, threshold, speed)
python evaluate_yolo.py --data data/dataset_602020/data.yaml                  # -> reports/yolo_test/
python evaluate_yolo.py --data data/dataset_602020/data.yaml --split valid    # -> reports/yolo_valid/
```

## Dataset notes

- 802 images = 336 distinct source photos; Roboflow made 3 augmented copies (flip, +-15 deg
  rotation) of each training photo.
- Original Roboflow split by source photo: 70/20/10 (test = 34 bottles). Re-split to
  60/20/20 (202/67/67 source photos) keeping all copies of a photo in the same split.
- Fixed: 3 polygon labels converted to boxes; 4 exact duplicate images removed from train.
