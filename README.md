# DATAQuest7.0

Insurance Coverage Bundle Prediction for a Hackathon Submission

## Overview
DATAQuest7.0 is a machine learning hackathon project.
In this year's edition the focus was  on predicting the most suitable insurance coverage bundle for each customer using profile and policy history data provided by an insurance brokerage network.

The target variable is `Purchased_Coverage_Bundle`, a 10-class label ranging from 0 to 9. The goal is to infer the bundle a customer is most likely to purchase from structured tabular data.

## Business Objective
Insurance products are most effective when the recommendation matches the customer profile. This project was built to support that decision by modeling the relationship between customer attributes, policy behavior, broker context, and claim history.

In practice, the model helps identify patterns such as:

- household composition and dependent load,
- income and affordability signals,
- policy loyalty and prior claims behavior,
- broker and employer frequency effects,
- vehicle ownership and auto-risk indicators.

## Repository Contents

- `solution.py`: inference pipeline with preprocessing and feature engineering logic.
- `data/`: training, test, engineered, encoded, and sample submission files.
- `model_training.ipynb`: model development and experimentation notebook.
- `data_preprocessing.ipynb`: preprocessing and feature engineering notebook.
- `ensemble_config.json`: saved ensemble configuration and feature list.
- `xgb_model.json`: persisted XGBoost model artifact.
- `feature_importance_ranking.csv`: ranked feature importance export.
- `submission.csv`: example submission generated from the project pipeline.

## Data Overview

The dataset includes customer, policy, broker, employer, and claims-related variables. The main source files are:

- `data/train.csv`
- `data/test.csv`
- `data/sample_submission.csv`

Intermediate processed datasets are also included for traceability:

- `data/train_encoded.csv`
- `data/test_encoded.csv`
- `data/train_engineered.csv`
- `data/test_engineered.csv`

## Modeling Approach

The project follows a structured tabular modeling workflow:

1. Clean missing values and standardize categorical fields.
2. Build derived features from household, financial, loyalty, broker, and vehicle signals.
3. Encode categorical variables using mappings learned during training.
4. Train tree-based models on the engineered feature set.
5. Combine model outputs through a weighted ensemble.

The saved ensemble configuration currently records weights for LightGBM, XGBoost, and CatBoost. The selected features in `solution.py` and `ensemble_config.json` reflect the final feature set used for inference.

## Feature Engineering Summary

The strongest signals in the project come from combinations of original and engineered features. Key groups include:

- household structure: total dependents, family presence, young children indicators,
- financial profile: income tiering, log income, income per capita, stress score,
- policy history: loyalty score, claims rate, safety score,
- vehicle profile: vehicle ownership, multi-vehicle flags, auto exposure ratios,
- operational context: broker frequency, employer frequency, processing complexity,
- interaction features: deductible rank, family-auto score, rider intensity.

The ranked feature export in `feature_importance_ranking.csv` confirms that household size, broker history, income, and family-related signals were among the most informative predictors.

## Reproducing the Project

The repository is organized for inspection and reuse of the training outputs rather than a full training pipeline script. To reproduce the documented workflow:

1. Review the preprocessing logic in `data_preprocessing.ipynb`.
2. Inspect the training and modeling decisions in `model_training.ipynb`.
3. Use `solution.py` to apply the same preprocessing and generate predictions from the saved model artifacts.
4. Compare outputs with `submission.csv` and `data/sample_submission.csv`.

## Inference Pipeline

`solution.py` contains the production-style prediction flow used in this repository:

- load the saved model artifact,
- apply the same preprocessing steps used during training,
- align the feature columns with the saved feature list,
- predict the most likely `Purchased_Coverage_Bundle` for each `User_ID`.

The script is designed to keep preprocessing consistent between training and prediction, which is critical for stable tabular model performance.

## Submission Format

Submissions must follow this structure:

```csv
User_ID,Purchased_Coverage_Bundle
TEST_001,3
TEST_002,7
TEST_003,1
```

`User_ID` identifies each row in the test set, and `Purchased_Coverage_Bundle` contains the predicted class label.

## Project Outcome

This hackathon submission demonstrates that strong results in insurance recommendation tasks come from domain-driven feature engineering rather than raw model complexity alone. The project emphasizes customer profile interpretation, claim risk, affordability, and broker history as the main drivers of bundle selection.

## Notes

- The repository contains saved experiment outputs and processed datasets, not only source code.
- The documentation intentionally reflects the current workspace contents and does not reference scripts that are not present here.
- If you want, this README can be extended with a competition summary section, team credits, or final metrics once those details are available.
