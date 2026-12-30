"""Forecasting methods. Each takes past sales and returns the next h days."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from . import config as C


def zero(v, h): return np.zeros(h)
def naive(v, h): return np.full(h, v[-1])
def seasonal_naive(v, h): return np.resize(v[-7:], h)
def moving_average(v, h): return np.full(h, v[-28:].mean())


def ets(v, h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(v, trend="add", damped_trend=True, seasonal="add",
                                 seasonal_periods=7, initialization_method="estimated").fit()
    return np.clip(m.forecast(h), 0, None)


def arima(v, h):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SARIMAX(v, order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=0, maxiter=60)
    return np.clip(m.forecast(h), 0, None)


def croston(v, h, a=0.1, sba=False):
    """Smooth the sale size and the gap between sales separately."""
    idx = np.flatnonzero(v)
    if not len(idx):
        return np.zeros(h)
    size, gap, last = v[idx[0]], idx[0] + 1.0, idx[0]
    if len(idx) > 1:
        gap = np.diff(idx).mean()
    for i in idx[1:]:
        size += a * (v[i] - size)
        gap += a * (i - last - gap)
        last = i
    return np.full(h, size / gap * ((1 - a / 2) if sba else 1))


def sba(v, h): return croston(v, h, sba=True)


def tsb(v, h, a=0.1, b=0.05):
    """Smooth sale size and the daily chance of a sale, so dying items fade out."""
    nz = v[v > 0]
    if not len(nz):
        return np.zeros(h)
    size, prob = nz[0], (v > 0).mean()
    for x in v:
        prob += b * ((x > 0) - prob)
        if x > 0:
            size += a * (x - size)
    return np.full(h, size * prob)


PER_SERIES = {"zero": zero, "naive": naive, "snaive": seasonal_naive, "ma28": moving_average,
              "ets": ets, "arima": arima, "croston": croston, "sba": sba, "tsb": tsb}


def ml_forecast(y, cal, prices, meta, end):
    """One gradient boosting model for all items. Every sales feature is at least
    28 days old, so nothing from the forecast window can leak in."""
    h = C.HORIZON
    known = np.where(np.arange(y.shape[1]) < end, y, np.nan)  # hide the future
    days = np.arange(end - C.ML_TRAIN_DAYS, end + h)
    df = pd.DataFrame(known.T)
    lag = df.shift(h)
    feats = {f"lag{k}": df.shift(k) for k in (28, 35, 42, 364)}
    for w in (7, 28, 90):
        feats[f"mean{w}"] = lag.rolling(w).mean()
    feats["zero_share"] = (lag == 0).astype(float).where(lag.notna()).rolling(56).mean()
    pr = pd.DataFrame(prices[:, : y.shape[1]].T)
    feats["price"] = pr
    feats["price_rel"] = pr / pr.shift(1).rolling(90, min_periods=1).mean()
    n = y.shape[0]
    X = [f.to_numpy()[days].ravel() for f in feats.values()]
    c = cal.iloc[days]
    snap = c["snap_" + C.STORE[:2]].to_numpy()
    for col in (c.wday.to_numpy(), c.date.dt.day.to_numpy(), c.month.to_numpy(), snap,
                c.event_name_1.notna().to_numpy().astype(int)):
        X.append(np.repeat(col, n))
    X.append(np.tile(meta.dept_id.astype("category").cat.codes.to_numpy(), len(days)))
    X = np.column_stack(X).astype(np.float32)
    t = known[:, days].T.ravel()
    train = np.repeat(days < end, n)
    # an item counts only once it is on sale (it has a price)
    ok = train & ~np.isnan(np.column_stack([feats["price"].to_numpy()[days].ravel()])[:, 0])
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.06,
                                      max_leaf_nodes=63, min_samples_leaf=100,
                                      random_state=C.SEED, early_stopping=False)
    m.fit(X[ok], t[ok])
    return m.predict(X[~train]).reshape(h, n).T
