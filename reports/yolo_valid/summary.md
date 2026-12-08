# YOLO evaluation on the valid set (67 images)

## Detection metrics

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Defect | 1.000 | 0.976 | 1.000 | 0.923 |
| Intact | 0.960 | 0.966 | 0.995 | 0.949 |
| all | 0.980 | 0.971 | 0.998 | 0.936 |

## Per-image outcome (top box, conf >= 0.25)

| Class | correct | wrong class | poor box | missed |
|---|---|---|---|---|
| Defect | 37 | 1 | 0 | 0 |
| Intact | 28 | 0 | 0 | 1 |
| All | 65 | 1 | 0 | 1 |

Accuracy (right class and IoU >= 0.5): **0.970**. Defect precision 1.000 / recall 0.974, Intact precision 0.966 / recall 0.966. Extra boxes: 2.

## Box quality

IoU of the top box with the labelled box: mean 0.9342, median 0.9489; 98% of boxes have IoU >= 0.75.

## Speed and size

0.6 ms preprocess + 7.5 ms inference + 0.9 ms postprocess = **9.0 ms/image (111 FPS)** on NVIDIA GeForce RTX 2050, batch 1. 3.14 M parameters, 6.2 MB.

Training: 100 epochs (19.4 min), best epoch 100.

Threshold sweep: see threshold_sweep.png / .csv (choose a threshold on the validation set, not on test).
