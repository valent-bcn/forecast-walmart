"""Minimum stock rules and a day-by-day stock simulation.

Policy: review at closing time each day. If stock on hand plus stock on order is at or
below the minimum, order enough batches to get above it. An order placed on day t with
lead time L is on the shelf at the opening of day t+L+1. Unmet demand is lost.
"""
import numpy as np
from scipy.stats import norm
from . import config as C

RULES = ["cover", "avgmax", "normal", "normal_lt", "fcst_err", "quantile"]


def lead_draws(L, n, rng):
    return np.clip(np.rint(rng.normal(L, C.LEAD_TIME_CV * L, n)), 1, None).astype(int)


def minimum_stock(rule, hist, future, L, sl):
    """Minimum stock for each simulated day (units, rounded up)."""
    d = hist[-C.STATS_DAYS:]
    mu, sd, z, sl_sd = d.mean(), d.std(ddof=1), norm.ppf(sl), C.LEAD_TIME_CV * L
    n = len(future)
    if rule == "cover":
        s = mu * (L + C.COVER_DAYS)
    elif rule == "avgmax":
        s = d.max() * np.ceil(L * (1 + 2 * C.LEAD_TIME_CV))
    elif rule == "normal":
        s = mu * L + z * sd * np.sqrt(L)
    elif rule == "normal_lt":
        s = mu * L + z * np.sqrt(L * sd ** 2 + (mu * sl_sd) ** 2)
    elif rule == "quantile":
        rng = np.random.default_rng(C.SEED)
        ls = lead_draws(L, 4000, rng)
        cs = np.r_[0, np.cumsum(d)]
        st = rng.integers(0, len(d) - ls + 1)
        s = np.quantile(cs[st + ls] - cs[st], sl, method="higher")
    elif rule == "fcst_err":
        # 28-day average forecast, updated daily; safety from its own past L-day errors
        allv = np.r_[hist, future]
        cs = np.r_[0, np.cumsum(allv)]
        t = np.arange(len(hist) - C.STATS_DAYS, len(hist) - L + 1)
        err = (cs[t + L] - cs[t]) - (cs[t] - cs[t - 28]) / 28 * L
        t0 = len(hist) + np.arange(n)          # information up to the close of the day
        f = (cs[t0 + 1] - cs[t0 - 27]) / 28
        s = f * L + z * np.sqrt((err ** 2).mean() + (mu * sl_sd) ** 2)
    return np.ceil(np.broadcast_to(s, n) - 1e-9).astype(int)


def simulate(dem, s, Q, leads):
    """Returns closing stock and units sold per day."""
    n = len(dem)
    arrive = np.zeros(n + int(leads.max()) + 2, int)
    on_hand, on_order = int(s[0]) + Q, 0
    stock, sold = np.zeros(n, int), np.zeros(n, int)
    for t in range(n):
        on_hand += arrive[t]
        on_order -= arrive[t]
        sold[t] = min(on_hand, dem[t])
        on_hand -= sold[t]
        stock[t] = on_hand
        pos = on_hand + on_order
        if pos <= s[t]:
            q = Q * ((s[t] - pos) // Q + 1)
            arrive[t + leads[t] + 1] += q
            on_order += q
    return stock, sold


def evaluate(hist, future, L, sl, rule):
    dem = future.astype(int)
    s = minimum_stock(rule, hist, future, L, sl)
    Q = max(1, int(np.ceil(hist[-C.STATS_DAYS:].mean() * C.ORDER_DAYS)))
    rng = np.random.default_rng(C.SEED + L)      # same lead times for every rule
    fill, out, avg = [], [], []
    for r in range(C.LEAD_TIME_DRAWS):
        stock, sold = simulate(dem, s, Q, lead_draws(L, len(dem), rng))
        fill.append(sold.sum() / dem.sum())
        out.append((sold < dem).sum())
        avg.append(stock.mean())
        if r == 0:
            path = stock[: C.PATH_DAYS]
    return dict(min=round(float(s.mean()), 1), fill=round(float(np.mean(fill)), 4),
                lost_days=round(float(np.mean(out)), 1), stock=round(float(np.mean(avg)), 2),
                path=path.tolist(), s=s[: C.PATH_DAYS].tolist() if rule == "fcst_err" else int(s[0]))
