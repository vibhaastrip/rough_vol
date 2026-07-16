import numpy as np
import pandas as pd

def compute_m_q_delta(log_sigma: pd.Series, q, delta ) -> float:
    diffs = log_sigma.diff(delta).dropna()
    return ((diffs.abs() )**q ).mean()

def compute_zeta_q(log_sigma, q, deltas: np.ndarray) -> tuple:
    m_values = np.array([compute_m_q_delta(log_sigma, q,d)for d in deltas])
    log_delta = np.log(deltas)
    log_m = np.log(m_values)

    slope, intercept = np.polyfit(log_delta, log_m, deg=1)
    return slope, intercept

def estimate_H(log_sigma,
               q_values = np.array([0.5,1,1.5,2,3]),
               deltas = np.arange(1,31))-> dict:
    zetas =[]
    intercepts = []
    for q in q_values:
        slope, intercept = compute_zeta_q(log_sigma, q, deltas)
        zetas.append(slope)
        intercepts.append(intercept)
    zetas = np.array(zetas)

    H_unconstrained , c = np.polyfit(q_values, zetas, deg = 1)
    H_origin = np.sum(q_values*zetas) /np.sum(q_values**2)

    return {
            "q_values": q_values,
            "deltas": deltas,
            "zeta_q": zetas,
            "intercepts": intercepts,
            "H_unconstrained": H_unconstrained,
            "unconstrained_intercept": c,
            "H_through_origin": H_origin,
        }