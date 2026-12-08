# YOLO evaluation on the test set (67 images)

## Detection metrics

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Defect | 1.000 | 0.952 | 0.970 | 0.822 |
| Intact | 0.918 | 0.963 | 0.978 | 0.871 |
| all | 0.959 | 0.958 | 0.974 | 0.846 |

## Per-image outcome (top box, conf >= 0.25)

| Class | correct | wrong class | poor box | missed |
|---|---|---|---|---|
| Defect | 38 | 2 | 0 | 0 |
| Intact | 27 | 0 | 0 | 0 |
| All | 65 | 2 | 0 | 0 |

Accuracy (right class and IoU >= 0.5): **0.970**. Defect precision 1.000 / recall 0.950, Intact precision 0.931 / recall 1.000. Extra boxes: 1.

## Box quality

IoU of the top box with the labelled box: mean 0.915, median 0.9381; 99% of boxes have IoU >= 0.75.

## Speed and size

0.6 ms preprocess + 7.5 ms inference + 0.8 ms postprocess = **9.0 ms/image (111 FPS)** on NVIDIA GeForce RTX 2050, batch 1. 3.14 M parameters, 6.2 MB.

Training: 100 epochs (19.4 min), best epoch 100.

Threshold sweep: see threshold_sweep.png / .csv (choose a threshold on the validation set, not on test).
