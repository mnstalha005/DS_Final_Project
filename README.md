# Home Credit Default Risk Prediction

Data Science Final Project — FAST National University of Computer and Emerging Sciences (Fall 2026).

## Project Overview

This project predicts whether a loan applicant is likely to face payment difficulties using the Home Credit Default Risk dataset. It covers data cleaning, exploratory data analysis (EDA), feature engineering, binary classification, model evaluation and interpretation.

The target is `TARGET`: 0 indicates no recorded payment difficulties and 1 indicates payment difficulties. Because only about 8.07% of the labeled records belong to class 1, ROC-AUC is the primary comparison metric rather than accuracy.

## Dataset

Download the dataset provided by the instructor on Google Classroom (GCR). Extract the archive and place these three files directly inside the `data/` folder (not inside an additional nested folder).

| File | Rows | Columns | Purpose |
|---|---:|---:|---|
| `application_train.csv` | 307,511 | 122 | Labeled dataset for training, validation and testing |
| `application_test.csv` | 48,744 | 121 | Unlabeled inference data |
| `HomeCredit_columns_description.csv` | 219 | 5 | Feature descriptions |

Raw datasets are not included in the GitHub repository. Keep the `data/` directory excluded through `.gitignore`. The held-out test results reported below come from the labeled dataset, not from `application_test.csv`.

## Repository Structure

```text
DS_Final_Project/
├── data/                              # local dataset files (ignored by Git)
├── notebooks/
│   └── Data_Science_Final_Project.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preparation.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   └── train.py
├── reports/
│   ├── model_leaderboard.csv
│   ├── combined_roc_curves.png
│   ├── combined_pr_curves.png
│   └── logistic_odds_ratios.csv
├── slides/
├── .gitignore
├── requirements.txt
└── README.md
```

The notebook contains the complete analysis and saved outputs. The `src/` package provides a reusable classification training and evaluation workflow. The `reports/` and `slides/` directories are used for project documentation.

## Setup Instructions

The project was developed using Python 3.14 on Windows. The main dependency versions are pinned in `requirements.txt`.

### 1. Clone the repository

```powershell
git clone https://github.com/mnstalha005/DS_Final_Project.git
cd DS_Final_Project
```

Repository access is required if it is private. Alternatively, download or obtain a copy of the repository from the project team.

### 2. Create a virtual environment and install dependencies

Run these commands from the project root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### 3. Prepare the dataset

```powershell
New-Item -ItemType Directory -Force data
```

Place the three CSV files listed above in this directory.

### 4. Run the notebook

Launch Jupyter from the `notebooks/` directory because the notebook loads data from `../data`.

```powershell
cd notebooks
..\.venv\Scripts\python.exe -m notebook
```

Open `Data_Science_Final_Project.ipynb`, select the environment's Python kernel and run the cells in order. The saved notebook already contains the project results. Running all cells again includes model training and 25 cross-validation fits, so it can be computationally expensive.

### 5. Run the modular training workflow (optional)

From the project root:

```powershell
.\.venv\Scripts\python.exe -m src.train --help
.\.venv\Scripts\python.exe -m src.train --data-dir data --reports-dir reports/script_run
```

The script trains and evaluates the five classifiers and saves a model leaderboard and Ridge tuning results. It does not replace the notebook's full EDA and diagnostic visualizations. A separate output directory avoids overwriting the notebook's reported results.

## Methodology

### Data Cleaning and Exploration

- Audited missing values, duplicate records, structural nulls and rare categorical values.
- Flagged the `DAYS_EMPLOYED` sentinel value of 365243 and replaced it with a missing value.
- Converted negative day counts to positive year or day scales.
- Examined outliers using IQR, target imbalance, feature distributions, default rates and correlations.
- Used median and mode imputation, missingness indicators and a 60% missing-value drop threshold with an exception for `OWN_CAR_AGE`.

### Feature Engineering and Preprocessing

Five domain features were added:

| Feature | Definition |
|---|---|
| `credit_income_ratio` | Credit amount / income |
| `annuity_income_ratio` | Annuity / income |
| `credit_annuity_ratio` | Credit amount / annuity |
| `income_per_person` | Income / family size |
| `external_score_mean` | Mean of available external credit scores |

The preprocessing pipeline uses one-hot encoding for low-cardinality categoricals and frequency encoding for high-cardinality categoricals. Logistic regression uses log1p transformations for income and credit amounts and standard scaling for numerical features. Tree-based models use unscaled numerical inputs.

### Data Splitting and Evaluation

| Split | Records | Approximate share |
|---|---:|---:|
| Training | 184,506 | 60% |
| Validation | 61,502 | 20% |
| Held-out test | 61,503 | 20% |

Stratified splits and a fixed random seed of 42 were used. Fitted preprocessing is learned from training data and fitted independently within each cross-validation fold. Thresholds are optimized on validation data by maximizing class-1 F1. The held-out test data is not used to fit models or tune thresholds.

### Models

Ordinary Least Squares (OLS) is included as a diagnostic experiment to demonstrate why linear regression is unsuitable for binary classification. The five evaluated classifiers are:

| Model | Configuration |
|---|---|
| Vanilla Logistic Regression | Weak L2 penalty, C=1000, unweighted |
| L2 Logistic Regression | C=0.01 selected from 0.01, 0.1 and 1.0, balanced class weights |
| L1 Logistic Regression | C=0.01, liblinear solver, balanced class weights |
| Decision Tree | Entropy, max depth=5, min samples per leaf=100, balanced class weights |
| Random Forest | 100 trees, entropy, max depth=12, min samples per leaf=50, sqrt feature sampling, bootstrap, balanced class weights |

## Final Model Leaderboard

The following results are taken from the saved final notebook. Models are ranked by mean ROC-AUC from stratified five-fold cross-validation. The test metrics are measured on the independent held-out test set.

| Rank | Model | CV ROC-AUC (mean ± SD) | Test ROC-AUC | Threshold (default / tuned) | Precision (default / tuned) | Recall (default / tuned) | F1 (default / tuned) | Log Loss | Brier Score |
|---:|---|---|---:|---|---|---|---|---:|---:|
| 1 | L1 Logistic Regression | 0.7483 ± 0.0032 | 0.7500 | 0.50 / 0.6489 | 0.1617 / 0.2256 | 0.6800 / 0.4336 | 0.2613 / 0.2968 | 0.5906 | 0.2023 |
| 2 | L2 Logistic Regression | 0.7481 ± 0.0031 | 0.7501 | 0.50 / 0.6527 | 0.1627 / 0.2266 | 0.6824 / 0.4328 | 0.2627 / 0.2975 | 0.5903 | 0.2022 |
| 3 | Vanilla Logistic Regression | 0.7480 ± 0.0030 | 0.7503 | 0.50 / 0.1432 | 0.5361 / 0.2281 | 0.0105 / 0.4282 | 0.0205 / 0.2977 | 0.2483 | 0.0682 |
| 4 | Random Forest | 0.7443 ± 0.0030 | 0.7476 | 0.50 / 0.5661 | 0.1802 / 0.2172 | 0.6044 / 0.4528 | 0.2776 / 0.2936 | 0.5482 | 0.1824 |
| 5 | Decision Tree | 0.7211 ± 0.0056 | 0.7225 | 0.50 / 0.6442 | 0.1652 / 0.2028 | 0.5954 / 0.4439 | 0.2586 / 0.2784 | 0.6087 | 0.2100 |

Precision, recall and F1 are reported for class 1. ROC-AUC, log loss and Brier score are calculated from probability scores and do not depend on the classification threshold. See [the full leaderboard CSV](reports/model_leaderboard.csv) for the numerical results and model configurations.

## Selected Model

L1 Logistic Regression is selected using the predefined cross-validation ranking rule, not the held-out test scores. It has a mean CV ROC-AUC of 0.7483 and a test ROC-AUC of 0.7500. Its optimized threshold is approximately 0.6489 and its tuned test F1 score is 0.2968.

L1 regularization assigns zero coefficients to 105 of the 213 processed predictors and retains 108 non-zero coefficients. The three logistic regression models have very similar discrimination performance, so the small differences should not be interpreted as proof of a meaningful superiority.

## Evaluation Plots and Interpretation

- [Combined ROC curves](reports/combined_roc_curves.png)
- [Combined Precision-Recall curves](reports/combined_pr_curves.png)
- [Logistic regression odds ratios](reports/logistic_odds_ratios.csv)

Odds ratios are calculated as the exponential of each coefficient. They describe model-based associations on the processed feature scale, not causal effects.

## Limitations

- The positive class is relatively rare and the selected model still misses some risky applicants.
- Balanced class weighting improves minority-class detection but does not guarantee well-calibrated probabilities. The unweighted model has lower test log loss and Brier score.
- The project uses the application tables rather than additional credit-history tables.
- Further calibration, fairness assessment and external validation would be needed before using the model for real lending decisions.

This repository is intended for academic learning and evaluation, not production credit approval.

## Interactive Notebook Dashboard

The project includes an offline dashboard built using HTML, CSS and JavaScript.

### How to Run

1. Open dashboard/index.html in a web browser.
2. Click Choose notebook.
3. Select notebooks/Data_Science_Final_Project.ipynb.
4. Explore the saved graphs, tables, model comparisons and notebook sections.

The dashboard dynamically reads saved notebook outputs without retraining models. No additional dependencies or internet connection are required.
