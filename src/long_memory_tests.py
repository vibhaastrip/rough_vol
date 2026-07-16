import numpy as np
import pandas as pd

def integrated_variance(sigma_sq, t):
    return sigma_sq.rolling(window=t).sum().dropna()

def V_t_scaling(sigma, t_values):
    sigma_sq = sigma ** 2
    V =[]

    for t in t_values:
        I_t = integrated_variance(sigma_sq,t)
        V.append(I_t.var())
    return np.array(V)

def estimate_gamma(sigma, t_values):
    V = V_t_scaling(sigma, t_values)
    slope, intecept = np.polyfit(np.log(t_values), np.log(V), deg = 1)
    gamma = 2-slope
    return gamma , slope

def fractional_diff_weights(d,n_terms):
    weights = np.zeros(n_terms)
    weights[0] = 1.0
    for k in range(1, n_terms):
        weights[k] = weights[k-1]*(k-1-d)/k
    return weights

def fractional_difference(x,d,n_terms = 200):
    weights = fractional_diff_weights(d,n_terms)
    x_vals = x.values
    n = len(x_vals)
    result = np.full(n, np.nan)

    for t in range(n_terms,n):
        window = x_vals[t-n_terms+1: t+1][::-1]
        result[t] = np.dot(weights, window)
    
    return pd.Series(result, index=x.index).dropna()


def acf(series, max_lag) :
    x = series.values - series.values.mean()
    n = len(x)
    denom = np.sum(x ** 2)
    return np.array([np.sum(x[:n - k] * x[k:]) / denom for k in range(1, max_lag + 1)])