import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from datetime import timedelta
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt

# Create output folder
OUT_DIR = "prophet_project_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

#########################
# 1) Generate dataset
#########################
def generate_synthetic_series(start="2018-01-01", periods=24*365*4, freq="H", seed=42):
    """
    Generate hourly time series covering multiple years with trend, daily & yearly seasonality,
    random shocks, and exogenous signals like "temperature" and "promo".
    """
    rng = pd.date_range(start=start, periods=periods, freq=freq)
    np.random.seed(seed)
    t = np.arange(len(rng))
    # Trend (slow upward)
    trend = 0.0002 * (t**1.05)
    # Daily seasonality (hourly pattern)
    daily = 2.5 * np.sin(2 * np.pi * (t % 24) / 24)
    # Weekly seasonality (weekend effect)
    weekly = 0.8 * np.where(rng.weekday < 5, 1.0, 1.2)
    # Yearly seasonality using dayofyear
    doy = rng.dayofyear.values
    yearly = 1.2 * np.sin(2 * np.pi * doy / 365.25)
    # Temperature-like exogenous (annual + daily)
    temp = 10 + 8 * np.sin(2 * np.pi * (doy / 365.25)) + 3 * np.sin(2 * np.pi * (t % 24) / 24) + np.random.normal(0,0.8,len(rng))
    # Promotion flag: occasional promotions lasting a few days
    promo = np.zeros(len(rng))
    for year in range(0, 4):
        start_idx = np.random.randint(2000, 8000)
        promo[start_idx:start_idx+48*7] = 1  # one-week promotion
    # Noise + occasional spikes
    noise = np.random.normal(0, 0.7, len(rng))
    spikes = np.random.choice([0, 10, -8, 0], size=len(rng), p=[0.985, 0.005, 0.005, 0.005])
    # Combine to form target
    value = 50 + 5*trend + daily + weekly + yearly + 0.6*temp + 3*promo + noise + spikes
    df = pd.DataFrame({"ds": rng, "y": value, "temp": temp, "promo": promo})
    return df

df = generate_synthetic_series()
print(f"Generated dataset: {df.shape[0]} rows from {df['ds'].min()} to {df['ds'].max()}")

#########################
# 2) Feature engineering
#########################
def add_time_features(df):
    df = df.copy()
    df["hour"] = df["ds"].dt.hour
    df["dayofweek"] = df["ds"].dt.dayofweek
    df["month"] = df["ds"].dt.month
    df["day"] = df["ds"].dt.day
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    # rolling and lag features (careful with lookahead; create using training subset later)
    return df

df = add_time_features(df)

def create_rolling_lag_features(df, lags=[1,24,168], windows=[24,168]):
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    for w in windows:
        df[f"rolling_mean_{w}"] = df["y"].shift(1).rolling(window=w, min_periods=1).mean()
        df[f"rolling_std_{w}"] = df["y"].shift(1).rolling(window=w, min_periods=1).std().fillna(0)
    # Fourier terms for yearly seasonality (useful for linear models)
    df["sin_year"] = np.sin(2*np.pi*df["ds"].dt.dayofyear/365.25)
    df["cos_year"] = np.cos(2*np.pi*df["ds"].dt.dayofyear/365.25)
    return df

df = create_rolling_lag_features(df)
print("Added time, lag and rolling features. Sample:")
print(df.head(3).T)

#########################
# 3) Train / Val / Test split
#########################
# Use last 3 months as test, previous 3 months as validation
test_period = 24*30*3  # ~3 months hourly
val_period = 24*30*3
train_df = df.iloc[:- (val_period + test_period)].copy()
val_df = df.iloc[- (val_period + test_period):-test_period].copy()
test_df = df.iloc[-test_period:].copy()

print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

#########################
# Helper: evaluation metrics
#########################
def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask]-y_pred[mask]) / y_true[mask]))*100

def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": mape(y_true, y_pred)
    }

#########################
# 4) Baseline model: SARIMAX with exog features
#########################
from statsmodels.tsa.statespace.sarimax import SARIMAX
def train_sarimax(train, val, exog_cols=None, order=(1,0,1), seasonal_order=(0,1,1,24)):
    exog_cols = exog_cols or []
    train_y = train["y"]
    val_y = val["y"]
    train_exog = train[exog_cols] if len(exog_cols)>0 else None
    val_exog = val[exog_cols] if len(exog_cols)>0 else None
    model = SARIMAX(train_y, exog=train_exog, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    preds = fit.predict(start=val.index[0], end=val.index[-1], exog=val_exog)
    return fit, preds

exog_features = ["temp", "promo", "is_weekend", "sin_year", "cos_year"]
sarimax_model, sarimax_val_preds = train_sarimax(train_df, val_df, exog_cols=exog_features)
sarimax_val_metrics = evaluate(val_df["y"], sarimax_val_preds)
print("SARIMAX validation metrics:", sarimax_val_metrics)

#########################
# 5) Prophet model (if available)
#########################
prophet_available = False
try:
    # prophet package can be installed as "prophet" or "fbprophet"
    from prophet import Prophet
    prophet_available = True
except Exception:
    try:
        from fbprophet import Prophet
        prophet_available = True
    except Exception:
        prophet_available = False

prophet_val_metrics = None
prophet_val_preds = None
prophet_model = None

if prophet_available:
    # Prepare data for Prophet
    # Prophet expects columns 'ds' and 'y'; additional regressors must be added
    p_train = train_df[["ds","y"]].copy()
    p_val = val_df[["ds","y"]].copy()
    # Add regressors
    for r in exog_features:
        p_train[r] = train_df[r].values
        p_val[r] = val_df[r].values
    prophet_model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True, changepoint_prior_scale=0.05)
    for r in exog_features:
        prophet_model.add_regressor(r)
    prophet_model.fit(p_train)
    future = p_val.drop(columns=["y"])  # ds + regressors
    prophet_forecast = prophet_model.predict(future)
    prophet_val_preds = prophet_forecast["yhat"].values
    prophet_val_metrics = evaluate(val_df["y"].values, prophet_val_preds)
    print("Prophet validation metrics:", prophet_val_metrics)
else:
    print("Prophet not available in this environment. Skipping Prophet training.")

#########################
# 6) Final training on train+val and test evaluation
#########################
trainval_df = pd.concat([train_df, val_df])

# SARIMAX final
final_sarimax_model, sarimax_test_preds = train_sarimax(trainval_df, test_df, exog_cols=exog_features)
sarimax_test_metrics = evaluate(test_df["y"], sarimax_test_preds)
print("SARIMAX test metrics:", sarimax_test_metrics)

# Prophet final (if available)
prophet_test_metrics = None
prophet_test_preds = None
if prophet_available and prophet_model is not None:
    p_trainval = trainval_df[["ds","y"]].copy()
    p_test = test_df[["ds","y"]].copy()
    for r in exog_features:
        p_trainval[r] = trainval_df[r].values
        p_test[r] = test_df[r].values
    final_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=True, changepoint_prior_scale=0.05)
    for r in exog_features:
        final_prophet.add_regressor(r)
    final_prophet.fit(p_trainval)
    future_test = p_test.drop(columns=["y"])
    test_forecast = final_prophet.predict(future_test)
    prophet_test_preds = test_forecast["yhat"].values
    prophet_test_metrics = evaluate(test_df["y"].values, prophet_test_preds)
    print("Prophet test metrics:", prophet_test_metrics)

#########################
# 7) Walk-forward cross validation (simple) on last 12 weeks
#########################
def walk_forward_cv(df, initial_weeks=24*7*20, horizon_hours=24*7*4, step=24*7):
    """
    A simple expanding-window walk-forward CV.
    initial_weeks: how many hours to start with
    horizon_hours: forecasting horizon for each fold
    step: step size between folds (hours)
    Returns aggregated metrics.
    """
    metrics = []
    start = initial_weeks
    while start + horizon_hours <= len(df):
        train = df.iloc[:start].copy()
        test = df.iloc[start:start+horizon_hours].copy()
        # Fit SARIMAX quickly (no exog to keep it fast), predict
        try:
            m = SARIMAX(train["y"], order=(1,0,1), seasonal_order=(0,1,1,24), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            preds = m.predict(start=test.index[0], end=test.index[-1])
            metrics.append(evaluate(test["y"], preds))
        except Exception as e:
            # skip fold on failure
            pass
        start += step
    # average
    if len(metrics)==0:
        return {}
    agg = {k: np.mean([m[k] for m in metrics]) for k in metrics[0].keys()}
    return agg

cv_metrics = walk_forward_cv(df, initial_weeks=24*7*52, horizon_hours=24*7*2, step=24*7*2)
print("Walk-forward CV metrics (SARIMAX):", cv_metrics)

#########################
# 8) Save predictions and metrics
#########################
results = []
results.append({"model":"SARIMAX_val", **sarimax_val_metrics})
results.append({"model":"SARIMAX_test", **sarimax_test_metrics})
if prophet_val_metrics is not None:
    results.append({"model":"Prophet_val", **prophet_val_metrics})
if prophet_test_metrics is not None:
    results.append({"model":"Prophet_test", **prophet_test_metrics})
if cv_metrics:
    results.append({"model":"WalkForwardCV_SARIMAX", **cv_metrics})

metrics_df = pd.DataFrame(results)
metrics_df.to_csv(os.path.join(OUT_DIR,"metrics_summary.csv"), index=False)

# Save test predictions
test_out = test_df[["ds","y"]].copy().reset_index(drop=True)
test_out["sarimax_pred"] = sarimax_test_preds
if prophet_test_preds is not None:
    test_out["prophet_pred"] = prophet_test_preds
test_out.to_csv(os.path.join(OUT_DIR,"test_predictions.csv"), index=False)

# Save a short markdown report
report = f"""# Project Report - Advanced Time Series Forecasting

**Dataset:** Synthetic hourly dataset from {df['ds'].min().date()} to {df['ds'].max().date()} ({len(df)} rows).

## Tasks Completed
1. Generated a multi-year hourly time series with trend, daily/weekly/yearly seasonality, 
   temperature-like exogenous signal, and promotion flags.
2. Engineered time features, lags (1,24,168), rolling statistics (24,168), Fourier yearly terms.
3. Built and evaluated a SARIMAX baseline with exogenous regressors: {exog_features}.
4. (If available) Trained a Prophet model with additional regressors and compared results.
5. Performed a simple walk-forward cross validation and summarized metrics.
6. Saved predictions and metrics in the outputs folder.

## Summary Metrics
{metrics_df.to_markdown(index=False) if not metrics_df.empty else "No metrics available."}

## Notes and next steps
- Prophet may not be installed in all environments. To enable Prophet, install via `pip install prophet` (or `pip install fbprophet` for older forks).
- Consider automating hyperparameter tuning (grid search for SARIMAX orders, Prophet changepoint_prior_scale).
- Try additional exogenous variables (holidays, economic indicators) and feature selection.
- For production, containerize this script and add reproducible seeds for promotions/event placements.
"""

with open(os.path.join(OUT_DIR,"report.md"), "w", encoding="utf-8") as f:
    f.write(report)

print(f"Saved metrics to {os.path.join(OUT_DIR,'metrics_summary.csv')}")
print(f"Saved test predictions to {os.path.join(OUT_DIR,'test_predictions.csv')}")
print(f"Saved brief report to {os.path.join(OUT_DIR,'report.md')}")
print(f"Outputs saved in folder: {OUT_DIR}")
