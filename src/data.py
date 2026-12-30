"""Load one store from M5 and pick the demo items."""
import numpy as np
import pandas as pd
from . import config as C

RAW, OUT = "data/raw", "data/processed"
PATTERNS = ["smooth", "erratic", "intermittent", "lumpy"]


def load():
    cal = pd.read_csv(f"{RAW}/calendar.csv", parse_dates=["date"])
    s = pd.read_csv(f"{RAW}/sales_train_evaluation.csv")
    s = s[s.store_id == C.STORE].reset_index(drop=True)
    p = pd.read_csv(f"{RAW}/sell_prices.csv")
    p = p[p.store_id == C.STORE].pivot(index="item_id", columns="wm_yr_wk", values="sell_price")
    y = s.filter(regex=r"^d_\d+$").to_numpy(float)
    prices = p.reindex(index=s.item_id, columns=cal.wm_yr_wk).to_numpy(float)
    return s[["item_id", "dept_id", "cat_id"]], y, cal, prices


def first_sale(v):
    nz = np.flatnonzero(v)
    return int(nz[0]) if len(nz) else len(v)


def pattern(v):
    """Syntetos-Boylan classes from demand spacing (ADI) and size variation (CV2)."""
    v = v[first_sale(v):]
    nz = v[v > 0]
    if len(nz) < 2:
        return None
    adi, cv2 = len(v) / len(nz), nz.var() / nz.mean() ** 2
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


def choose(meta, y):
    """Sample items per pattern using ONLY days before the held-out year."""
    past = y[:, : y.shape[1] - C.SIM_DAYS]
    df = meta.copy()
    df["pattern"] = [pattern(v) for v in past]
    df["avg"] = past[:, -C.STATS_DAYS:].mean(1)
    old = np.array([first_sale(v) for v in past]) < past.shape[1] - 2 * C.STATS_DAYS
    active = past[:, -56:].sum(1) > 0
    df = df[old & active & df.pattern.notna()]
    rng = np.random.default_rng(C.SEED)
    sample, show = [], []
    for p in PATTERNS:
        g = df[df.pattern == p].sort_values("avg")
        # showcase: a mid-volume and a high-volume item of each pattern
        s = [g.index[int(q * (len(g) - 1))] for q in np.linspace(0.5, 0.9, C.SHOWCASE_PER_PATTERN)]
        rest = [i for i in g.index if i not in s]
        k = min(len(rest), C.ITEMS_PER_PATTERN - len(s))
        sample += s + sorted(rng.choice(rest, k, replace=False).tolist())
        show += s
    return df.loc[sample, "pattern"], show, df.pattern.value_counts().to_dict()


def fill_closed(y, cal):
    """Replace 25 December (store closed) with the same weekday a week earlier."""
    y = y.copy()
    d = cal.date[: y.shape[1]]
    for i in np.flatnonzero((d.dt.month == 12) & (d.dt.day == 25)):
        y[:, i] = y[:, i - 7]
    return y
