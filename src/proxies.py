import numpy as np
import pandas as pd
import yfinance as yf

def fetch_daily_ohlc(ticker, start, end = None) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress= False , auto_adjust=False)
    df = df.dropna()
    return df

def parkinson_variance(df: pd.DataFrame) -> pd.Series:
    

    log_hl = np.log(df['High']/df['Low'])
    rv = (log_hl ** 2 ) / (4 * np.log(2))
    rv.name = "parkinson_variance"
    return rv

def fetch_intraday_5(ticker, days_back:int = 59) -> pd.DataFrame:
    df = yf.download(ticker, period=f"{days_back}d", intervals="5m", progress = False, auto_adjust=False)
    df = df.dropna()
    return df

def realised_variance_intraday(df: pd.DataFrame) -> pd.Series:
    log_price = np.log(df["Close"])
    log_returns = log_price.diff().dropna()
    log_returns.index = log_returns.index.tz_localize(None)
    daily_rv = log_returns.groupby(log_returns.index.date).apply(lambda x: (x **2).sum())
    daily_rv.index = pd.to_datetime(daily_rv)
    daily_rv.name = "realised_variance"
    return daily_rv

def daily_vol_series(ticker, start, end = None) ->pd.Series:
    df = fetch_daily_ohlc(ticker, start, end)
    variance = parkinson_variance(df)
    sigma = np.sqrt(variance)
    sigma.name = f"{ticker}_sigma"
    return sigma


