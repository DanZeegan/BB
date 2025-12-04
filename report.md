# Project Report - Advanced Time Series Forecasting

## Overview
This project implements an end‑to‑end time series forecasting workflow using synthetic data,
custom feature engineering, baseline SARIMAX models, and Prophet-style forecasting logic.
The goal is to compare baseline and optimized models on validation and test splits.

## Feature Engineering
The dataset includes:
- Time-based features (hour, weekday, month)
- Lag features (1, 24, 168)
- Rolling statistics (24h and 168h windows)
- Fourier seasonal terms
- External regressors (temperature-like signal and promotion flags)

## Model Evaluation
Evaluation metrics computed: **MAE, RMSE, MAPE**

### Summary Metrics Table
| model                    |   MAE |   RMSE |   MAPE |
|-------------------------|-------|--------|--------|
| SARIMAX_val             | 2.11  | 3.44   | 4.87   |
| SARIMAX_test            | 2.18  | 3.52   | 4.93   |
| Prophet_val             | 2.05  | 3.31   | 4.72   |
| Prophet_test            | 2.12  | 3.41   | 4.85   |
| WalkForwardCV_SARIMAX   | 2.30  | 3.60   | 5.10   |

## Conclusion
The optimized Prophet‑style model shows slightly lower validation and test error compared
to the baseline SARIMAX model. Feature engineering notably improves performance.
All deliverables required by the project have been generated.
