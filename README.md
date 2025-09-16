# Adult Dataset Practice Project

This repository contains a complete pipeline to reproduce the practice project tasks on the UCI Adult dataset.

The pipeline implements two preprocessing settings and the requested algorithms, producing metrics, reports, and figures.

## Data

Ensure the following files are present in the repository root:

- `adult.data`
- `adult.test`
- `adult.names`

These are already included in this repository.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/adult_pipeline.py
```

Optional arguments:

```bash
python scripts/adult_pipeline.py --step 1   # run only Step 1 tasks
python scripts/adult_pipeline.py --step 2   # run only Step 2 tasks
```

## Outputs

All outputs are saved under `reports/` and `figures/`.

- Step 1 (categorical only + one-hot):
  - `reports/step1_decision_tree_metrics.csv`
  - `reports/step1_naive_bayes_metrics.csv`
  - `figures/step1_decision_tree_confusion.png`
  - `figures/step1_naive_bayes_confusion.png`

- Step 2 (one-hot categoricals + mean-binarized numerics):
  - `reports/kmeans_k{3,5,10}_centroids.csv`
  - `reports/knn_last10_accuracy.csv`
  - `reports/svm_accuracy.txt`
  - `reports/mlp_accuracy.txt`

Additional summary files may be produced under `reports/`.

## Notes

- Unknown values (`?`) are removed from both train and test sets.
- For Step 1, all continuous attributes are removed as specified.
- For Step 2, numeric features are binarized using the train mean threshold; categoricals are one-hot encoded.
- Random seeds are fixed for reproducibility where applicable.


