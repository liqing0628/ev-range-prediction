# EV Range Prediction — Multi-Model Ensemble Learning

[![R](https://img.shields.io/badge/R-4.5.0-276DC3?logo=r)](https://www.r-project.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Models](https://img.shields.io/badge/Models-13-blue)]()

> **Electric Vehicle Range Prediction: Regression & Classification — A 13-Model Comparative Study**
>
> Predict EV driving range using static vehicle specifications with 5 regression and 8 classification models.

---

## 📋 Overview

This project systematically compares **13 machine learning models** (5 regression + 8 classification) on the task of predicting electric vehicle driving range, using **6 datasets** from 3 independent real-world sources covering theoretical specs, government registration statistics, and commercial fleet operations.

| Task | Models | Best Performer | Key Metric |
|------|--------|:---:|:---:|
| **Regression** (predict exact km) | LM, Decision Tree, SVR, Random Forest, XGBoost | XGBoost | R² = 0.9544 |
| **Classification** (range ≥ 400km?) | Logistic Regression, LDA, QDA, Decision Tree, KNN, SVM, Random Forest, XGBoost | Random Forest | F1 = 0.9625 |

---

## 📊 Datasets

6 datasets from 3 sources, covering **theory → statistics → real-world scenarios**:

| # | Dataset | Source | Rows | Description |
|:--:|------|------|------:|------|
| 01 | `01_ev_specs.csv` ★ | [ev-database.org](https://ev-database.org/) | 507 | **Primary dataset**: 2025 global EV specs (60+ brands, 22 features). Hand-supplemented with 29 additional models. |
| 02 | `02_ev_population.csv` | [Washington State DOL](https://catalog.data.gov/dataset/electric-vehicle-population-data) | 191,408 | Real BEV registration data (sampled 4,000). Cross-brand/year validation. |
| 03 | `03_Commuter.csv` | [RWTH Aachen](https://doi.org/10.18154/RWTH-2024-02237) | 2,250 | Commuter fleet trips — highway cruising pattern. |
| 04 | `04_GeriatricCare.csv` | RWTH Aachen | 13,272 | Geriatric care fleet — high-frequency short trips. |
| 05 | `05_RuralCarsharing.csv` | RWTH Aachen | 2,080 | Rural car-sharing — longer distance trips. |
| 06 | `06_UrbanCarsharing.csv` | RWTH Aachen | 3,809 | Urban car-sharing — frequent start/stop. |

> **Note**: Datasets 03–06 are split from a single RWTH Aachen fleet dataset by `fleet_scenario`. Temperature data ranges from −7.2°C to 37.6°C, enabling cold-weather energy analysis.

---

## 🏗️ Project Structure

```
.
├── .Rprofile                 # R project config (CRAN mirror)
├── .gitignore
├── README.md
├── 工作总结.md               # Full project documentation (Chinese)
│
├── data/                     # 6 original CSV datasets (~52 MB)
│   ├── 01_ev_specs.csv       # ★ Primary dataset
│   ├── 02_ev_population.csv  # Washington EV registrations
│   ├── 03_Commuter.csv
│   ├── 04_GeriatricCare.csv
│   ├── 05_RuralCarsharing.csv
│   └── 06_UrbanCarsharing.csv
│
├── scripts/                  # R analysis scripts (4 files)
│   ├── 01_data_preprocessing.R    # Data cleaning & feature engineering
│   ├── 02_eda_analysis.R          # Exploratory data analysis (18 charts)
│   ├── 03_regression_models.R     # 5 regression models training
│   └── 04_classification_models.R # 8 classification models training
│
├── output/                   # Generated outputs (reproducible)
│   ├── regression_results.csv      # Regression model comparison table
│   ├── classification_results.csv  # Classification model comparison table
│   ├── *_report.txt                # Analysis reports
│   └── ...
│
└── figures/                  # Generated charts (22 PNGs)
    ├── 01–10_*.png           # EDA charts
    ├── 14–18_*.png           # Fleet scenario charts
    ├── 19–21_*.png           # Regression evaluation charts
    └── 22–25_*.png           # Classification evaluation charts
```

---

## 🔬 Methods

### Regression Models (5)

| Model | Type | Package | Hyperparameter Tuning |
|-------|------|---------|----------------------|
| Linear Regression | Linear | `stats` | — |
| Decision Tree | Non-linear | `rpart` | `cp` ∈ [0.001, 0.05] |
| SVR (RBF Kernel) | Non-linear | `e1071` | `C` ∈ {0.1,1,5,10}, `σ` ∈ {0.01,0.05,0.1} |
| Random Forest | Ensemble | `randomForest` | `ntree`=500, `mtry` ∈ {2,4,6,8,10} |
| XGBoost | Ensemble | `xgboost` | `nrounds` ∈ {50,100,200}, `depth` ∈ {3,5,7} |

**Metrics**: R² (primary), MAE (km), RMSE (km)

### Classification Models (8)

| Model | Type | Package | Hyperparameter Tuning |
|-------|------|---------|----------------------|
| Logistic Regression | Linear | `stats` | — |
| LDA | Linear | `MASS` | — |
| QDA | Non-linear | `MASS` | — |
| Decision Tree | Non-linear | `rpart` | `cp` ∈ [0.001, 0.03] |
| KNN | Non-linear | `class` | `k` ∈ {3,5,7,9,11,15} |
| SVM (RBF Kernel) | Non-linear | `e1071` | `C` ∈ {0.1,1,5,10}, `σ` ∈ {0.01,0.05,0.1} |
| Random Forest | Ensemble | `randomForest` | `ntree`=500, `mtry` ∈ {2,4,6,8,10} |
| XGBoost | Ensemble | `xgboost` | `nrounds` ∈ {50,100,200}, `depth` ∈ {3,5} |

**Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC

All models use **10-fold cross-validation** (XGBoost: 5-fold due to memory constraints), **70/30 train-test split** with stratified sampling, and `set.seed(123)` for reproducibility.

---

## 📈 Key Results

### Regression Performance

| Rank | Model | R² | MAE (km) | RMSE (km) |
|:--:|------|------|------|------|
| 🥇 | **XGBoost** | 0.9544 | 15.29 | 22.49 |
| 🥈 | SVR | 0.9515 | 16.84 | 23.28 |
| 🥉 | Random Forest | 0.9425 | 18.66 | 25.90 |
| 4 | Linear Regression | 0.9234 | 23.14 | 29.58 |
| 5 | Decision Tree | 0.8811 | 28.97 | 36.89 |

### Classification Performance

| Rank | Model | Accuracy | F1-Score |
|:--:|------|------|------|
| 🥇 | **Random Forest** | 0.9603 | 0.9625 |
| 🥈 | Logistic Regression | 0.9536 | 0.9560 |
| 🥈 | XGBoost | 0.9536 | 0.9560 |
| 4 | LDA | 0.9470 | 0.9494 |
| 5 | SVM | 0.9338 | 0.9383 |

### Key Findings

1. **Battery capacity is the dominant predictor** — Pearson `r = 0.88` with range, XGBoost Gain = 78.86%
2. **Ensemble methods significantly outperform single trees** — RF/XGBoost reduce error by ~40% vs. single Decision Tree
3. **Simple models can match complex ones** when the decision boundary is near-linear — Logistic Regression (F1=0.9560) tied with XGBoost in classification
4. **EVs are more efficient in city driving** — contrary to ICE vehicles, urban start-stop patterns enable regenerative braking energy recovery (~25% range advantage over highway cruising)
5. **Cold temperature doubles energy consumption** — at −5°C, energy/km ≈ 2× that at 25°C

---

## 🚀 Quick Start

### Prerequisites

- **R ≥ 4.0** with the following packages:
  ```r
  install.packages(c("caret", "randomForest", "xgboost", "e1071", "rpart",
                     "MASS", "class", "dplyr", "tidyr", "ggplot2", "corrplot", "pROC"))
  ```

### Run the Analysis

```bash
git clone https://github.com/liqing0628/ev-range-prediction.git
cd ev-range-prediction
```

Run scripts in order (from R or RStudio):

```r
# 1. Data preprocessing
source("scripts/01_data_preprocessing.R")

# 2. Exploratory data analysis
source("scripts/02_eda_analysis.R")

# 3. Regression models (5 methods)
source("scripts/03_regression_models.R")

# 4. Classification models (8 methods)
source("scripts/04_classification_models.R")
```

> ⚠️ **Memory note**: `02_ev_population.csv` is 191K rows (~45 MB). The preprocessing script samples 4,000 BEV records. Full regression/classification training requires ~4 GB RAM. XGBoost grid search uses 5-fold CV to stay within 16 GB RAM limits.

---

## 📚 References

Key literature supporting this work (see `工作总结.md` for the full 23-reference list):

- Yang et al. (2025) — *Optimizing EV Range Prediction Using ML*. SciTePress.
- Kaya & Çodur (2025) — *Market Size & Range Prediction in EVs*. Turkish J. Forecasting.
- Durrani et al. (2025) — *Lightweight ML for EV Forecasting on Edge*. Scientific Reports.
- Amin et al. (2025) — *EV Range Prediction: Systematic Review (80 papers)*. World EV Journal.
- RWTH Aachen University (2024) — *BEVs in Commercial Fleets: Field Test Data*. DOI: [10.18154/RWTH-2024-02237](https://doi.org/10.18154/RWTH-2024-02237).

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

**Data sources**: ev-database.org (publicly accessible), Washington State DOL (government open data), RWTH Aachen (open-access research data, CC-BY license).
