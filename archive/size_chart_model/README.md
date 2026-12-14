# Archived: size-chart image classifier

A Swin-tiny classifier (and the OCR-labeling pipeline that bootstrapped its training
data) was tried for picking the size-chart image before OCR. It was archived in favor of
OCR-only extraction (`scripts/extract_size_chart_images.py`).

- `scripts/`: dataset builder, training, scoring, audit and evaluation scripts. They were
  written to run as `scripts.*` from the repo root, so move them back into `scripts/` to
  run them. `build_training_v2.py` and the evaluators import `build_size_chart_dataset`.
- `models/`: `size-chart-swin` (round 1) and `size-chart-swin-v2` (round 2) weights.
- Generated data (`data/build1000`, `data/train_v2`, `data/score5000*`, ...) was left in
  `data/`.

Estimated results (judged by eye, no human-labeled ground truth): round 2 flagged 4.9% of
4,998 unseen images, with about 86% precision and a roughly 95% recall estimate. Needs
`torch`, `torchvision` and `transformers`, which are still in `pyproject.toml`.


## Original README section

## Train a size-chart image classifier

Organize labeled images into two folders:

```text
data/
  size_chart/
    chart_001.jpg
    chart_002.jpg
  other/
    product_001.jpg
    product_002.jpg
```

Train a fine-tuned Swin classifier:

```bash
uv run python scripts/train_size_chart_classifier.py \
  --data-dir data \
  --output models/size-chart-swin \
  --epochs 10
```

The script creates stratified train, validation, and test splits, reports test
accuracy and a confusion matrix, and saves the best validation-F1 checkpoint.

Classify a folder without modifying the source files:

```bash
uv run python scripts/classify_size_chart_images.py \
  --model models/size-chart-swin \
  --input incoming-images \
  --output classified-images \
  --threshold 0.85
```

The classifier copies images into `classified-images/size_chart`,
`classified-images/other`, or `classified-images/review` for uncertain predictions.

