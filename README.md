<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/ML-Ensemble-00D9FF?style=for-the-badge" alt="Machine Learning">
</p>

<h1 align="center">⛈️ Weather Rain Prediction</h1>
<h3 align="center">Ensemble Model Comparison — Random Forest vs AdaBoost</h3>

<p align="center">
  <strong>A reproducible ML pipeline comparing ensemble methods for binary rain prediction</strong><br>
  Built for clarity, extensibility, and production-ready evaluation practices.
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Models](#-models)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Usage](#-usage)
- [Benchmark Results](#-benchmark-results)
- [Methodology](#-methodology)
- [Troubleshooting](#-troubleshooting)
- [References](#-references)

---

## 🎯 Overview

This project benchmarks **Random Forest** and **AdaBoost** classifiers on a weather dataset with binary rain prediction (`RainTomorrow`). By varying `n_estimators` (2 vs 200), we empirically study the bias–variance tradeoff and ensemble size effects on generalization performance.

| Aspect | Details |
|--------|---------|
| **Task** | Binary classification |
| **Target** | `RainTomorrow` (0 = No, 1 = Yes) |
| **Approach** | Comparative ensemble learning |
| **Validation** | Holdout (80/20) + 5-fold stratified CV |
| **Reproducibility** | `random_state=42` throughout |

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Modular Pipeline** | Clean separation of data loading, training, validation, and reporting |
| **Dual Validation** | Holdout test set + 5-fold cross-validation for robust estimates |
| **Encoding Agnostic** | Automatic `LabelEncoder` for categorical columns |
| **Comparison Reports** | Side-by-side RF vs AdaBoost for n=2 and n=200 |
| **Zero Config** | Single entry point, sensible defaults, minimal dependencies |
| **Reproducible** | Fixed random seeds for deterministic results |

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Input
        A[data/weather.csv]
    end

    subgraph Preprocessing
        B[Load & Drop NA]
        C[Label Encode Categoricals]
        D[Feature/Target Split]
    end

    subgraph Training
        E[80/20 Split]
        F[RF n=2]
        G[RF n=200]
        H[AdaBoost n=2]
        I[AdaBoost n=200]
    end

    subgraph Evaluation
        J[Test Accuracy]
        K[5-Fold CV]
        L[Comparison Report]
    end

    A --> B --> C --> D --> E
    E --> F & G & H & I
    F & G & H & I --> J & K --> L
```

**Pipeline stages:**

1. **Load** → Read CSV, drop rows with missing values  
2. **Encode** → `LabelEncoder` for `object`/`category` columns  
3. **Split** → X (all except `RainTomorrow`), y (`RainTomorrow`)  
4. **Partition** → 80% train, 20% test, `random_state=42`  
5. **Train** → Fit all 4 models on training data  
6. **Evaluate** → Test accuracy + 5-fold CV per model  
7. **Compare** → RF vs AdaBoost for each n_estimators setting  

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Path** | `data/weather.csv` |
| **Target** | `RainTomorrow` (binary) |
| **Features** | `MinTemp`, `MaxTemp`, `Rainfall`, `WindSpeed`, `Humidity`, `Pressure`, ... |
| **Preprocessing** | Drop NA, encode categoricals |

### Schema (Representative)

| Column | Type | Description |
|--------|------|-------------|
| MinTemp | float | Minimum temperature (°C) |
| MaxTemp | float | Maximum temperature (°C) |
| Rainfall | float | Precipitation (mm) |
| WindSpeed | float | Wind speed |
| Humidity | float | Humidity (%) |
| Pressure | float | Atmospheric pressure |
| RainTomorrow | int | 0 = No rain, 1 = Rain (target) |

---

## 🤖 Models

| Model | n_estimators | max_features | Base Learner | Notes |
|-------|--------------|--------------|--------------|-------|
| Random Forest | 2 | 2 | Decision Tree | High variance, underfitting risk |
| Random Forest | 200 | 2 | Decision Tree | Strong ensemble, bagging |
| AdaBoost | 2 | — | Decision Stump | Weak learner combination |
| AdaBoost | 200 | — | Decision Stump | Boosting with many rounds |

- **Random Forest**: Bagging + feature subsampling; reduces variance.  
- **AdaBoost**: Sequential boosting; focuses on misclassified examples.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

**Option A — pip (recommended)**

```bash
git clone <repo-url>
cd weather-rain-prediction-ensemble-comparison
pip install -r requirements.txt
```

**Option B — Virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

**Option C — Conda**

```bash
conda create -n weather-ml python=3.11 -y
conda activate weather-ml
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

---

## 📁 Project Structure

```
weather-rain-prediction-ensemble-comparison/
├── main.py              # Entry point: load, train, evaluate, report
├── requirements.txt     # pandas, scikit-learn
├── README.md
└── data/
    └── weather.csv      # Weather observations, target: RainTomorrow
```

---

## 💻 Usage

### Basic run

```bash
python main.py
```

### Programmatic use

```python
from main import load_and_preprocess_data, train_and_evaluate_models
from sklearn.model_selection import train_test_split

X, y = load_and_preprocess_data("data/weather.csv")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
# results[name]["accuracy"] → test accuracy
# results[name]["model"]   → fitted classifier
```

---

## 📈 Benchmark Results

*Representative run (data may vary slightly):*

### Test Accuracy

| Model | Accuracy |
|-------|----------|
| RF (n=2) | 86.25% |
| RF (n=200) | 86.25% |
| AdaBoost (n=2) | 87.50% |
| AdaBoost (n=200) | 82.50% |

### 5-Fold Cross-Validation (Mean ± Std)

| Model | Mean CV | Fold Scores |
|-------|---------|-------------|
| RF (n=2) | 76.95% | Variable across folds |
| RF (n=200) | **83.21%** | More stable |
| AdaBoost (n=2) | 77.71% | Higher variance |
| AdaBoost (n=200) | 80.70% | Moderate stability |

### Head-to-Head Comparison

| n_estimators | Winner | RF | AdaBoost |
|--------------|--------|-----|----------|
| 2 | AdaBoost | 86.25% | **87.50%** |
| 200 | Random Forest | **86.25%** | 82.50% |

---

## 🔬 Methodology

| Component | Choice |
|-----------|--------|
| **Train/Test Split** | 80/20, `random_state=42` |
| **Cross-Validation** | 5-fold, stratified by default in `cross_val_score` |
| **Metric** | Accuracy (fraction correct) |
| **Encoding** | `LabelEncoder` for categoricals |
| **Missing Data** | Rows with any NA dropped |

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| `FileNotFoundError: data/weather.csv` | Run from project root; ensure `data/` exists and contains `weather.csv` |
| `ModuleNotFoundError: sklearn` | Run `pip install scikit-learn` |
| Different results across runs | Ensure `random_state=42` is used (already set in code) |
| Empty dataframe after `dropna()` | Check for excessive missing values; consider imputation |

---

## 📚 References

- [scikit-learn: Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [scikit-learn: AdaBoost](https://scikit-learn.org/stable/modules/ensemble.html#adaboost)
- [Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

---

<p align="center">
  <sub>Built with Python · scikit-learn · pandas</sub>
</p>
