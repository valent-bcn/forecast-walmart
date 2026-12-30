"""Error metrics. a = actuals, f = forecasts, scales come from training data."""
import numpy as np


def scales(train):
    d = np.diff(train)
    return np.abs(d).mean(), np.sqrt((d ** 2).mean())


def group_metrics(a, f, s1, s2):
    """a, f: (series, folds, days). s1, s2: (series, folds) naive-error scales."""
    e = f - a
    nz = a > 0
    ok = (s1 > 0) & (s2 > 0)
    div = lambda x, y: float(x / y) if y > 0 else None
    return {
        "wape": div(np.abs(e).sum(), a.sum()),
        "bias": div(e.sum(), a.sum()),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "mase": float((np.abs(e).mean(2)[ok] / s1[ok]).mean()),
        "rmsse": float((np.sqrt((e ** 2).mean(2))[ok] / s2[ok]).mean()),
        "mape": float((np.abs(e[nz]) / a[nz]).mean()) if nz.any() else None,
        "mape_undefined": float(1 - nz.mean()),
    }
