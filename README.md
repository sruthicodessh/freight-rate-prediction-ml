# Freight Rate Prediction Using Machine Learning

## Project Overview

This project develops an end-to-end machine learning pipeline to predict freight rates based on shipment characteristics, including pickup and delivery locations, distance, equipment type, weight, date, and market information.

The objective is to generate freight-rate predictions for unseen shipments using historical shipment data.

## Dataset

- Training records: 48,000
- Training period: January–October 2025
- Validation prediction records: 12,000
- December chart prediction records: 31

## Tech Stack

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- LightGBM
- Matplotlib
- Joblib

## Methodology

1. Data auditing and exploratory data analysis.
2. Data cleaning and missing-value handling.
3. Feature engineering, including route-based and temporal features.
4. Categorical encoding and numerical imputation.
5. Baseline model development.
6. LightGBM model development with log-transformed target.
7. Chronological validation using expanding training windows.
8. Final model training on all development records.
9. Prediction generation and scorer validation.

## Model Validation

Two chronological validation folds were used:

- Fold 1: Train on January–June 2025; validate on July 2025.
- Fold 2: Train on January–September 2025; validate on October 2025.

The evaluated models included a lane-and-equipment median baseline, standard LightGBM, and log-target LightGBM.

The log-target LightGBM achieved better RMSE and R² than standard LightGBM, while the median baseline achieved lower MAE and MAPE.

## Final Model

The final model uses LightGBM with a log-transformed target and time-related features.

Saved artifacts:

- `final_lightgbm_log_model.pkl`
- `final_preprocessor.pkl`
- `final_feature_columns.pkl`

## Prediction Outputs

- `validation_predictions.csv` — predictions for 12,000 validation records.
- `data/december-chart-inputs.csv` — predictions for 31 December dates.
- `scorer_results/candidate_december.png` — generated December prediction chart.

The supplied scorer successfully validated both prediction files.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the final model:

```bash
python -m src.models.train_final_model
```

Generate validation predictions:

```bash
python -m src.models.generate_validation_predictions
```

Generate December predictions:

```bash
python -m src.models.generate_december_predictions
```

Run the scorer:

```bash
python -m src.score --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

## Project Status

The final model has been trained, both prediction files have been generated, and the supplied scorer has validated the required outputs.
