# Rough Volatility

A Python research project replicating, validating and stress-testing the rough
volatility model of Gatheral, Jaisson & Rosenbaum (2014), "Volatility is Rough":
estimating the Hurst exponent of log-volatility from real market data, validating
the estimator against simulated ground truth, and testing whether classical
long-memory statistics are fooled by roughness alone.

## Overview

The project treats log-volatility as a fractional Ornstein-Uhlenbeck (fOU) process
and asks whether its roughness (Hurst exponent H) is genuinely below 0.5, the value
implied by classical stochastic volatility models (Heston, SABR, Hull-White), which
drive volatility with ordinary Brownian motion.

Headline results for S&P 500 log-volatility, 2000 to 2025:

- **Volatility is rough:** Ĥ = 0.091, 95% block-bootstrap CI [0.081, 0.126], far below 0.5.
- **Classical long-memory tests are fooled:** two independent tests "detect" long memory
  in simulated data that has none by construction.
- **Forecasting is a partial replication:** RFSV beats AR(5) at every horizon but does
  not beat HAR.
- **Roughness is stable across regimes**, with one exception (COVID 2020) that the data
  are too short to settle.

## Model

Log-volatility is modelled as a stationary fractional Ornstein-Uhlenbeck process:

```
X_t = m + nu * integral[-inf, t] exp(-alpha(t-s)) dW_s^H
sigma_t = exp(X_t)
```

where `W^H` is fractional Brownian motion with Hurst parameter `H < 0.5`, and `alpha`
is small enough that the process behaves, on any realistic observation window,
like pure fBM (Proposition 3.1 of the original paper).

`H` is estimated via the structure-function scaling law:

```
m(q, delta) = mean(|log(sigma_t+delta) - log(sigma_t)|^q) ~ K_q * delta^(qH)
```

using a two-stage log-log regression: first regress `log m(q, delta)` on `log delta`
to get a slope `zeta_q` for each moment `q`, then regress `zeta_q` on `q` to get `H`
as the final slope.

## Data

The paper's data source (the Oxford-Man Realized Library) has been discontinued, so
this project builds its own daily volatility proxy from free Yahoo Finance data
(`^GSPC`, `^FTSE`, `^IXIC`, `^GDAXI`, 2000 to 2025) using the Parkinson (1980)
estimator:

```
sigma_t^2 = (log(High_t / Low_t))^2 / (4 ln 2)
```

This is a deliberate compromise. Parkinson variance uses only daily high and low
prices, which is noisier than the intraday realised variance used in the paper,
because free intraday data covers only a trailing window of about 60 days.

## Pipeline

| Notebook | Purpose |
|---|---|
| `01_data_and_proxies` | Build the Parkinson volatility proxy for S&P 500, FTSE, NASDAQ and DAX |
| `02_structure_function_estimation` | Estimate H via the moment-scaling law and two-stage regression |
| `03_rfsv_simulation` | Simulate fOU/RFSV from exact fractional Gaussian noise (Cholesky); validate the H estimator against known ground truth |
| `04_autocovariance_validation` | Test whether Cov[log sigma] scales linearly in delta^(2H), and whether raw Cov[sigma] follows a simple power law (it should not) |
| `05_spurious_long_memory` | Test whether classical long-memory statistics falsely detect long-range dependence in rough, memoryless simulated data |
| `06_forecasting` | Benchmark the RFSV forecasting formula against AR(5) and HAR |
| `07_bias_and_robustness` | Block-bootstrap confidence interval on H; regime-stability tests |
| `08_writeup_and_results` | Full written report |

## Results

### 1. Estimating H (notebooks 02 and 03)

Before trusting the estimator on real data, it was tested on simulated paths with
known H:

| True H | Estimated H |
|---|---|
| 0.05 | 0.054 |
| 0.10 | 0.104 |
| 0.15 | 0.154 |
| 0.20 | 0.204 |
| 0.30 | 0.304 |

The estimator recovers the truth to within 0.005, with a small upward bias.

On real data:

| Index | Ĥ |
|---|---|
| S&P 500 | 0.091 |
| Other indices (FTSE, NASDAQ, DAX) | 0.074 to 0.079 |

All sit inside the original paper's cross-asset range (0.06 to 0.20).

### 2. Uncertainty on Ĥ (notebook 07)

A block bootstrap (250-day blocks, 500 resamples) gives:

**Ĥ (S&P 500) = 0.091, 95% CI [0.081, 0.126]**

The original paper reports point estimates only. The bootstrap mean (0.103) sits
above the point estimate, so the interval is asymmetric, but the whole interval is
far below 0.5.

### 3. Spurious long memory (notebook 05)

| | Test 1: variance scaling (implied gamma) | Test 2: fractional differencing, d = 0.4 |
|---|---|---|
| Real S&P data | 0.294 (long memory "detected") | residuals whitened (long memory "confirmed") |
| Simulated RFSV, true H = 0.1, **no long memory by construction** | 0.168 (long memory "detected") | residuals whitened (long memory "confirmed") |

The simulated data cannot have long memory (H < 0.5 means the autocorrelations are
summable), yet both classical tests report it. Roughness alone is enough to fool
them, which is the paper's central methodological claim.

### 4. Forecasting (notebook 06)

Ratio of forecast MSE to the variance of log-variance (lower is better):

| Horizon | RFSV | AR(5) | HAR |
|---|---|---|---|
| 1 day | 0.484 | 0.510 | **0.467** |
| 5 days | 0.626 | 0.634 | **0.586** |
| 20 days | 0.813 | 0.820 | **0.733** |

RFSV beats AR(5) at every horizon. Unlike the paper, it does not beat HAR here.
Likely reasons are the noisier Parkinson proxy, to which the H-dependent forecast
kernel is more sensitive than HAR's moving averages, and uncertainty in Ĥ. This is a
partial replication.

### 5. Regime stability (notebook 07)

| Period | Days | Ĥ |
|---|---|---|
| Pre-2008 (2000 to 2007) | 2,010 | 0.049 |
| GFC (2008 to 2009) | 505 | 0.098 |
| Calm era (2010 to 2019) | 2,516 | 0.096 |
| COVID (2020) | 253 | 0.228 |
| Post-COVID (2021 to 2025) | 1,255 | 0.090 |

Four of five regimes sit between 0.05 and 0.10, so roughness looks like a stable
property, including in periods after the paper's sample.

COVID is the exception. On the most volatile window (January to June 2020, 125 days,
lags 1 to 14), Ĥ = 0.278 with a block-bootstrap 95% CI of [0.11, 0.40]. That interval
lies above every other regime's point estimate but is wide and overlaps the
full-sample interval. The evidence that roughness changed during COVID is
suggestive, not conclusive: it rests on a single short episode.

## Limitations

- **Proxy quality:** daily Parkinson variance is coarser than intraday realised
  variance, which likely explains part of the forecasting gap to HAR.
- **One stress episode:** the COVID result relies on one 125-day window; several
  independent crisis windows would be a stronger test.
- **Estimator:** method of moments (structure functions) throughout, matching the
  paper, rather than full maximum likelihood.

## Usage

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in order; each uses outputs saved by earlier ones.

Estimate H on a saved volatility series:

```python
import sys; sys.path.append("src")
import pandas as pd, numpy as np
import structure_functions as sf

sigma = pd.read_csv("data/SPX_vol.csv", index_col=0, parse_dates=True).iloc[:, 0]
result = sf.estimate_H(np.log(sigma))
print(result["H_through_origin"])

H_boot = sf.block_bootstrap_H(np.log(sigma), block_size=250, n_bootstrap=500, seed=0)
print(np.percentile(H_boot, [2.5, 97.5]))
```

Simulate the RFSV model with a chosen H:

```python
import rfsv_simulation as rfsv
sigma_sim = rfsv.simulate_rfsv_sigma(n_days=3500, H=0.1, alpha=0.001, nu=0.3, m=-4.5, seed=42)
```

## Project structure

```
src/
  proxies.py               data fetching, Parkinson volatility proxy
  structure_functions.py   H estimation, block bootstrap
  rfsv_simulation.py       fGn / fOU / RFSV simulator
  autocovariance.py        delta^(2H) scaling diagnostics
  long_memory_tests.py     variance-scaling test, fractional differencing test
  forecasting.py           RFSV / AR / HAR forecasters
notebooks/                 01 to 08, run in order
data/                      saved volatility proxies (S&P 500, FTSE, NASDAQ, DAX)
```

## Reference

Gatheral, J., Jaisson, T., & Rosenbaum, M. (2014). Volatility is Rough. arXiv:1410.3394.
