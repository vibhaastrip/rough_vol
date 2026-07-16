import numpy as np
import pandas as pd
from numpy.polynomial import polynomial as P

def rfsv_forecast_weights(H, delta, r_max):
    u = np.arange( r_max) + 0.5 
    raw_weights= (np.cos(H * np.pi)/np.pi) / ((u+1) * u ** ( H + 0.5))
    return raw_weights/ raw_weights.sum()

def rfsv_forecast(log_var, H, delta, r_max=200):
    weights = rfsv_forecast_weights(H, delta, r_max)
    lookback = r_max * delta

    forecasts = pd.Series(index=log_var.index, dtype=float)
    values = log_var.values

    for t in range(lookback, len(values)):
        s = t- delta
        past = values[s: s -lookback : -delta][:r_max]
        if len(past) < r_max:
            continue
        forecasts.iloc[t] = np.dot(weights,past)

    return forecasts.dropna()

def ar_forecast(log_var, p , delta, window = 500):
    values = log_var.values
    n = len(values)
    forecasts = np.full(n, np.nan)

    for t in range(window + p, n-delta):
        train = values[t-window : t]
        X = np.column_stack([train[p-i-1: len(train) -i-1] for i in range(p)])
        y = train[p:]
        X = np.column_stack([np.ones(len(X)),X])
        coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)

        x_pred = np.concatenate([[1], values[t-1: t-p-1:-1]])
        forecasts[t+delta] = np.dot(coeffs, x_pred)

    return pd.Series(forecasts, index=log_var.index).dropna()

def har_forecast(log_var, delta, window = 500):
    values = log_var.values
    n = len(values)
    forecasts = np.full(n,np.nan)

    daily = values
    weekly = pd.Series(values).rolling(5).mean().values
    monthly = pd.Series(values).rolling(20).mean().values

    start = 20  + window
    for t in range(start, n - delta):
        train_idx= np.arange(t-window, t)
        X = np.column_stack([
            np.ones(window),
            daily[train_idx],
            weekly[train_idx],
            monthly[train_idx]
        ])
        y = values[train_idx + delta]
        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        coeffs, *_= np.linalg.lstsq(X[valid], y[valid], rcond=None)

        x_pred = np.array([1,daily[t],weekly[t],monthly[t]])
        forecasts[t+delta] = np.dot(coeffs, x_pred)
    return pd.Series(forecasts, index = log_var.index).dropna()

def forecast_ratio_P(log_var, forecast):
    common_idx = forecast.index.intersection(log_var.index)
    actual = log_var.loc[common_idx]
    pred = forecast.loc[common_idx]

    mse = ((actual - pred)**2).mean()
    var = (( actual - actual.mean())**2).mean()

    return mse/var

