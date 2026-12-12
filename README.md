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
│   └── dataset_602020/        created by step 1b (60/20/20 split by source photo)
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

Tested with Python 3.12.6, PyTorch 2.15.0 (CUDA 13.2), torchvision 0.29.2 and Ultralytics
8.4.230 on an RTX 2050 (4 GB). Run the commands from the project folder.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\activate
```

The prompt then starts with `(.venv)`. Activate it again each time you open a new terminal.

### 2. Install PyTorch with CUDA

Pick your system on https://pytorch.org/get-started/locally/ (Stable, Windows, Pip, Python,
your CUDA version) and run the `pip install torch torchvision ...` command it shows. Install
PyTorch first: the plain `pip install torch` gives a CPU-only version.

### 3. Install the other libraries

```powershell
pip install -r requirements.txt
```

This installs Ultralytics, PyYAML and Pillow.

### 4. Check that the GPU is found

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It should print `True` and your GPU's name. If it prints `False`, repeat step 2. Without a
GPU the scripts still run on the CPU, but training is much slower.

## Trained models

`models/` holds the exact models behind the results in `reports/`:

- `yolov8n_best.pt` - YOLOv8n, 100 epochs (best validation epoch)
- `resnet18_best.pt` - ResNet18 classifier, 30 epochs (best validation epoch 28)

`evaluate.py` and `evaluate_yolo.py` use them automatically when no training run is found,
so after cloning you can skip steps 1-3 and go straight to step 4. If you train your own
models, those are used instead; `--yolo` and `--cnn` choose a model explicitly.

## Run order

Run every command from the project folder with the venv active. The trained models and the
split dataset are already in the repository, so after cloning you can go straight to Step 4.

### Step 1. Check the original dataset

```powershell
python dataset_check.py --data data/roboflow_original/data.yaml --out reports/check_original
```

Checks the image files, class names and labels, looks for duplicate images, and tests
whether copies of the same photo appear in more than one split. Result: `reports/check_original/`.
It found 3 polygon labels, 4 exact duplicate images, and a split of about 70/20/10 by source
photo, which left only 34 test bottles.

### Step 1b. Re-split the dataset to 60/20/20

```powershell
python resplit.py --data data/roboflow_original/data.yaml --out data/dataset_602020
```

Splits the 336 source photos 60/20/20 (seed 42), keeping every copy of a photo in the same
split, converts the polygon labels to boxes and drops the duplicates. Result:
`data/dataset_602020/` with 202 / 67 / 67 photos (599 / 67 / 67 images).

Then check the new split the same way as Step 1:

```powershell
python dataset_check.py --data data/dataset_602020/data.yaml --out reports/check_602020
```

Result: `reports/check_602020/`, with no problems and no photo shared between splits.

### Step 2. Train YOLOv8n

```powershell
python train_yolo.py --data data/dataset_602020/data.yaml --batch 8
```

Fine-tunes COCO-pretrained YOLOv8n for 100 epochs at 640 px, using only the training and
validation sets. It took about 19 minutes on an RTX 2050 (4 GB). The shipped run is in
`runs/detect/runs_yolo/yolov8n/` (a new run is saved to `runs_yolo/yolov8n/`), and its best
model is `models/yolov8n_best.pt`: validation mAP50 0.998, mAP50-95 0.936.

### Step 3. Train the ResNet18 baseline

```powershell
python train_cnn.py --data data/dataset_602020/data.yaml
```

Fine-tunes ImageNet-pretrained ResNet18 on whole images (224 px) for 30 epochs, on the same
split. It took about 7 minutes. Result: `runs_cnn/resnet18/`; the best model (epoch 28,
validation accuracy 100%) is `models/resnet18_best.pt`.

### Step 4. Compare YOLO and the CNN on the test set

```powershell
python evaluate.py --data data/dataset_602020/data.yaml
```

Runs both models once on the 67 test bottles. Result: `reports/test_comparison/`, with the
comparison table, confusion matrices, a bar chart and the wrongly classified images.

| Model | Accuracy | F1 | Defect recall | ms/image |
|---|---|---|---|---|
| YOLOv8n | 0.970 | 0.969 | 0.950 (38/40) | 8.2 |
| ResNet18 | 0.985 | 0.985 | 0.975 (39/40) | 3.2 |

The difference is not significant (McNemar p = 1.00).

### Step 4b. Evaluate YOLO in detail

```powershell
python evaluate_yolo.py --data data/dataset_602020/data.yaml
```

Detection metrics per class, box accuracy (IoU), a confidence-threshold sweep, errors and
speed. Result: `reports/yolo_test/`: test mAP50 0.974, mAP50-95 0.846, mean IoU 0.915,
9.0 ms per image (about 111 FPS).

The same analysis on the validation set goes to `reports/yolo_valid/`:

```powershell
python evaluate_yolo.py --data data/dataset_602020/data.yaml --split valid
```

## Dataset notes

- 802 images = 336 distinct source photos; Roboflow made 3 augmented copies (flip, +-15 deg
  rotation) of each training photo.
- Original Roboflow split by source photo: 70/20/10 (test = 34 bottles). Re-split to
  60/20/20 (202/67/67 source photos) keeping all copies of a photo in the same split.
- Fixed: 3 polygon labels converted to boxes; 4 exact duplicate images removed from train.
