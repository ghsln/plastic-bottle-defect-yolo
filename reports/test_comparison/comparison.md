# YOLO vs CNN on the test set (67 images)

| Model | Accuracy | Precision | Recall | F1 | Defect recall | Intact recall | ms/image | Params (M) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8 (yolov8n) | 0.970 (0.925-1.000) | 0.966 (0.919-1.000) | 0.975 (0.938-1.000) | 0.969 (0.924-1.000) | 0.950 (0.875-1.000) | 1.000 (1.000-1.000) | 8.2 | 3.14 |
| CNN (resnet18) | 0.985 (0.955-1.000) | 0.982 (0.940-1.000) | 0.988 (0.958-1.000) | 0.985 (0.950-1.000) | 0.975 (0.917-1.000) | 1.000 (1.000-1.000) | 3.2 | 11.18 |

Precision, recall and F1 are macro averages over the two classes. Brackets: 95% bootstrap confidence interval.
YOLO is scored by the class of its highest-confidence box (conf >= 0.25); images with no box count as wrong (here: 0).

**McNemar's exact test:** only YOLO correct on 0 images, only CNN correct on 1; p = 1.000 (not significant at 0.05).

**YOLO detection (test):** mAP50 = 0.974, mAP50-95 = 0.846
