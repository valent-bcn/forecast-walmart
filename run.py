"""Reproduce everything: python run.py  ->  results/results.json"""
import json, time, warnings
import numpy as np
from joblib import Parallel, delayed
from src import config as C, data, inventory as inv, metrics
from src.methods import PER_SERIES, ml_forecast

t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)


def fit(name, v):
    try:
        f = PER_SERIES[name](v, C.HORIZON)
        if np.isfinite(f).all():
            return f, False
    except Exception:
        pass
    return PER_SERIES["ma28"](v, C.HORIZON), True


def main():
    meta, y, cal, prices = data.load()
    pat, show, counts = data.choose(meta, y)
    items = list(pat.index)
    clean = data.fill_closed(y, cal)
    T, h = y.shape[1], C.HORIZON
    ends = [T - h * (C.FOLDS - k) for k in range(C.FOLDS)]
    log("store", C.STORE, y.shape, "patterns", counts, "sample", len(items))

    ml = [ml_forecast(clean, cal, prices, meta, e) for e in ends]
    log("machine learning done")

    series = np.vstack([clean[items], clean.sum(0)])       # last row = whole store
    actual = np.vstack([y[items], y.sum(0)])
    jobs = [(m, i, k) for m in PER_SERIES for i in range(len(series)) for k in range(C.FOLDS)]
    res = Parallel(n_jobs=-1)(
        delayed(fit)(m, series[i, max(ends[k] - C.TRAIN_DAYS, 0):ends[k]]) for m, i, k in jobs)
    F = {m: np.zeros((len(series), C.FOLDS, h)) for m in PER_SERIES}
    failed = {}
    for (m, i, k), (f, bad) in zip(jobs, res):
        F[m][i, k] = f
        failed[m] = failed.get(m, 0) + bad
    F["ml"] = np.stack([np.vstack([p[items], p.sum(0)]) for p in ml], 1)
    log("statistical methods done; fallbacks to moving average:", failed)

    A = np.stack([actual[:, e:e + h] for e in ends], 1)
    S = np.array([[metrics.scales(series[i, data.first_sale(series[i]):e]) for e in ends]
                  for i in range(len(series))])
    p = pat.to_numpy()
    groups = {g: np.flatnonzero(p == g) for g in data.PATTERNS}
    groups["total"] = np.array([len(items)])
    for i in show:
        groups[str(i)] = np.array([items.index(i)])
    board = {g: {m: metrics.group_metrics(A[ix], F[m][ix], S[ix, :, 0], S[ix, :, 1]) for m in F}
             for g, ix in groups.items()}

    cut = T - C.SIM_DAYS
    combos = [(i, L, sl, r) for i in show for L in C.LEAD_TIMES for sl in C.SERVICE_LEVELS for r in inv.RULES]
    sims = Parallel(n_jobs=-1)(delayed(inv.evaluate)(clean[i, :cut], y[i, cut:], L, sl, r) for i, L, sl, r in combos)
    stock = {}
    for (i, L, sl, r), x in zip(combos, sims):
        stock.setdefault(str(i), {}).setdefault(str(L), {}).setdefault(str(sl), {})[r] = x
    log("inventory simulation done")

    hist0 = ends[0] - 56
    rnd = lambda a: np.round(a, 2).tolist()
    def pack(key, j, name, dept, pt):
        return dict(key=key, name=name, dept=dept, pattern=pt, hist=rnd(actual[j, hist0:]),
                    avg=round(float(actual[j, cut - C.STATS_DAYS:cut].mean()), 2),
                    zero=round(float((actual[j, ends[0]:] == 0).mean()), 3),
                    fc={m: rnd(F[m][j].ravel()) for m in F})
    out = dict(
        store=C.STORE, start=str(cal.date[hist0].date()), test_start=str(cal.date[ends[0]].date()),
        end=str(cal.date[T - 1].date()), sim_start=str(cal.date[cut].date()), horizon=h, folds=C.FOLDS,
        lead_times=C.LEAD_TIMES, service=C.SERVICE_LEVELS, lead_cv=C.LEAD_TIME_CV, order_days=C.ORDER_DAYS,
        cover_days=C.COVER_DAYS, counts=counts, n={g: int(len(ix)) for g, ix in groups.items()},
        fallbacks=failed, board=board, stock=stock,
        items=[pack("total", len(items), "Whole store", "All departments", "total")] +
              [pack(str(i), items.index(i), meta.item_id[i], meta.dept_id[i], pat[i]) for i in show])
    s = json.dumps(out, separators=(",", ":"), allow_nan=False)
    open("results/results.json", "w").write(s)
    log("wrote results/results.json", len(s) // 1024, "KB")


if __name__ == "__main__":
    main()
