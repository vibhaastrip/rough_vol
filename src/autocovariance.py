import numpy as np
import pandas as pd

def empirical_autocovariance(series, delta):
    x_t = series.iloc[:-delta] if delta > 0 else series
    x_t_delta = series.iloc[delta:] if delta>0 else series
    return np.cov(x_t.values, x_t_delta.values)[0,1]

def autocovariance_curve(series, deltas) :
    return np.array([empirical_autocovariance(series,d) for d in deltas])

