# A Binary Genetic Harris Hawks Optimisation with Deep Learning for DDoS Attack Detection Using the CICIoT2023 Dataset

This project is a complete Python research prototype for binary DDoS attack detection using CICIoT2023-style network traffic CSV files. It loads one or more CSV files, filters the data to Benign and DDoS traffic only, applies preprocessing and scaling, selects features using Binary Genetic Harris Hawks Optimisation (BGHHO), trains a TensorFlow/Keras MLP classifier, and saves evaluation results.

## What BGHHO Means

BGHHO means Binary Genetic Harris Hawks Optimisation. Harris Hawks Optimisation is a population-based metaheuristic inspired by cooperative hunting behavior. In this project it is adapted for binary feature selection, where each hawk is a binary feature mask:

- `1` means the feature is selected.
- `0` means the feature is not selected.

The implementation also adds genetic crossover, mutation, and elitism. Fitness is calculated as:

```text
fitness = alpha * error_rate + beta * feature_ratio
```

The default values are `alpha = 0.99` and `beta = 0.01`, so validation accuracy is prioritized while still encouraging fewer selected features.

## Why CICIoT2023

CICIoT2023 contains modern IoT network traffic with benign traffic and many attack categories, including multiple DDoS variants. This makes it useful for cybersecurity research on attack detection in IoT environments.

## Dataset Requirement

Place one or more CICIoT2023 CSV files in:

```text
dataset/
```

The loader automatically finds all `.csv` files in this folder and combines them into one dataframe.

## Label Conversion

This project performs binary DDoS detection, not multi-class intrusion detection.

- `BenignTraffic` or `Benign` is converted to `0`.
- Any label containing `DDoS` is converted to `1`.
- Other categories such as `DoS`, `Recon`, `Mirai`, `Spoofing`, `BruteForce`, and `Web-Based` are dropped.

The code automatically detects common label column names, including `Label`, `label`, `Attack_type`, `Attack Type`, `Category`, `Class`, and `Traffic Type`.

## Folder Structure

```text
bghho-ciciot2023-ddos-detection/
|
├── dataset/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── init.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── bghho.py
│   ├── models.py
│   ├── evaluation.py
│   ├── utils.py
│   └── main.py
├── results/
│   └── .gitkeep
├── requirements.txt
├── README.md
└── run.py
```

## Installation

Use Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

TensorFlow can be large. If installation fails, check that your Python version is supported by your TensorFlow release.

### Windows install troubleshooting

If pip fails with `OSError(28, 'No space left on device')`, the problem is disk space in the pip cache or Windows temporary directory, not the dataset folder. TensorFlow is a large download.

Try:

```powershell
python -m pip cache purge
python -m pip install --no-cache-dir -r requirements.txt
```

If the same error continues, free disk space on `C:` or temporarily point pip's temp directory to another drive with enough free space:

```powershell
mkdir D:\pip-temp
$env:TEMP="D:\pip-temp"
$env:TMP="D:\pip-temp"
python -m pip install --no-cache-dir -r requirements.txt
```

Using a virtual environment with Python 3.10, 3.11, or 3.12 is also recommended for TensorFlow-based research projects on Windows.

## How to Run

1. Place CICIoT2023 CSV files in `dataset/`.
2. Install dependencies.
3. Run the pipeline:

```bash
python run.py
```

## Expected Outputs

After a successful run, the `results/` folder contains:

- `scaler.joblib`
- `selected_features.txt`
- `selected_feature_indices.json`
- `ddos_mlp_model.keras`
- `metrics.json`
- `classification_report.txt`
- `confusion_matrix.png`
- `roc_curve.png`
- `convergence_curve.png`
- `training_accuracy.png`
- `training_loss.png`

## Evaluation Metrics

- Accuracy: overall proportion of correct predictions.
- Precision: proportion of predicted DDoS records that are truly DDoS.
- Recall: proportion of actual DDoS records correctly detected.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: ranking quality of predicted probabilities across thresholds.
- Confusion matrix: counts of true/false positives and true/false negatives.
- Classification report: per-class precision, recall, F1-score, and support.

## Configuration

Edit `src/config.py` to adjust experiment parameters.

Important settings include:

- `SAMPLE_SIZE`: use `None` for all rows or an integer for sampling.
- `USE_SMOTE`: apply SMOTE on the training set only when `True`.
- `NUM_HAWKS`: number of hawks in BGHHO.
- `MAX_ITER`: number of BGHHO optimization iterations.
- `FITNESS_CLASSIFIER`: `random_forest` or `logistic_regression`.
- `EPOCHS`: neural network training epochs.
- `BATCH_SIZE`: neural network batch size.

For quick testing:

```python
SAMPLE_SIZE = 50000
NUM_HAWKS = 5
MAX_ITER = 5
EPOCHS = 10
```

For stronger research experiments, increase these values and use more data.

## Notes on Large CICIoT2023 Files

CICIoT2023 files can be very large. If memory is limited:

- Use `SAMPLE_SIZE` in `src/config.py`.
- Start with small BGHHO parameters.
- Use `FITNESS_CLASSIFIER = "logistic_regression"` for faster feature selection.
- Run on a machine with enough RAM for combined CSV files.

Sampling uses stratified Benign/DDoS sampling when possible. If stratified sampling fails, the loader falls back to random sampling.

## Research Methodology Summary

1. Load CICIoT2023 CSV files from `dataset/`.
2. Strip column names and detect the label column automatically.
3. Keep only Benign and DDoS-related rows.
4. Convert labels to binary values.
5. Remove missing, infinite, non-numeric, constant, and duplicate features.
6. Scale features using `StandardScaler`.
7. Split into train and test sets with stratification.
8. Optionally apply SMOTE only to the training data.
9. Run BGHHO feature selection using a validation split from the training data.
10. Train an MLP on selected features.
11. Evaluate once on the held-out test set.

The final test set is never used during BGHHO feature selection. This avoids data leakage and produces a more academically valid evaluation.

## Limitations

This is a research prototype, not a production IDS. Results depend on dataset quality, preprocessing choices, selected CICIoT2023 files, sampling settings, and compute resources. The default BGHHO settings are intentionally moderate so the project can run on typical development machines.

## Future Improvements

- Add cross-validation for feature-selection stability analysis.
- Compare BGHHO with other feature selectors.
- Add transformer, CNN, or autoencoder-based classifiers.
- Add experiment tracking with MLflow or Weights & Biases.
- Support chunked feature engineering for extremely large CSV files.
- Add multiclass CICIoT2023 attack classification as a separate experiment.
