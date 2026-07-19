# NetElixir Hackathon 2026 - Ecommerce Revenue Forecasting

## Overview

This project predicts future ecommerce revenue using an ensemble of machine learning models. The solution combines the strengths of XGBoost, LightGBM, and CatBoost through a weighted ensemble to generate accurate forecasts.

The trained models and ensemble weights are bundled into a single serialized model (`pickle/model.pkl`) for efficient inference.

---

## Project Structure

```
.
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── output/
│   └── predictions.csv
│
├── pickle/
│   └── model.pkl
│
├── src/
│   ├── config/
│   ├── data/
│   ├── dataset/
│   ├── evaluation/
│   ├── features/
│   ├── forecasting/
│   └── pipeline/
│
├── train.py
├── predict.py
├── run.sh
├── requirements.txt
└── README.md
```

---

## Prerequisites

- Python 3.11 or later (Recommended: Python 3.11/3.12)
- pip

---

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd netelixir-hackathon-2026
```

### 2. Create a virtual environment

**macOS/Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Upgrade build tools (Recommended)

Some environments may encounter build issues while installing CatBoost if the build tools are outdated.

Run:

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running Inference

### Default

```bash
bash run.sh
```

### Custom Paths

```bash
bash run.sh <DATA_DIR> <MODEL_PATH> <OUTPUT_PATH>
```

Example:

```bash
bash run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

---

## Output

Predictions are generated as:

```
output/predictions.csv
```

---

## Model

The solution uses a weighted ensemble of:

- XGBoost
- LightGBM
- CatBoost

All trained models and ensemble weights are bundled into:

```
pickle/model.pkl
```

No model training occurs during inference.

---

## Training

To retrain the models:

```bash
python train.py
```

This will generate:

```
pickle/model.pkl
```

---

## Notes

- Ensure the required input dataset is available in the `data/` directory.
- The inference pipeline loads the bundled model directly from `pickle/model.pkl`.
- The generated predictions are written to the specified output path.

---

## Troubleshooting

### CatBoost installation error

If you encounter an error similar to:

```
ERROR: Failed building wheel for catboost
AttributeError: 'Distribution' object has no attribute 'dry_run'
```

upgrade the Python packaging tools before installing the requirements:

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

If the issue persists, ensure you are using **Python 3.11 or 3.12**, as some package versions may not yet provide pre-built wheels for newer Python releases.

---

## Authors

Shriya, Surya


# netelixir-hackathon-2026
Team Surya And Shriya
