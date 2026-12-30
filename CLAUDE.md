# Walmart M5: forecasting and inventory showcase

## Purpose

An illustrative project that compares different ways to forecast demand, measure
forecast error, and set minimum stock, using the public M5 Walmart dataset.

The data is well studied, so the goal is **not** a new finding or a leaderboard
score. The goal is to show how quickly AI can build a clear, presentable prototype.
When choices conflict, prefer explainable over accurate, and visual over exhaustive.

## Status

First version of all five parts works, for store CA_1.

- `python run.py` (about 4 min) recalculates everything into `results/results.json`.
- `streamlit run app.py` opens the app. It reads only that JSON, never the raw data,
  so people can use it from GitHub without downloading M5.
- `python tests/test_app.py` opens the app in 52 configurations.
- Settings and assumptions: `src/config.py`.

Not built yet: quantile forecasts with pinball loss, other stores, model tuning.

Streamlit was the user's choice, so that others can run the project on their own computer.

## Data

Source: https://zenodo.org/records/12636070 (copy of the Kaggle competition zip,
listed there as CC BY 4.0, md5 `86f57416a314197f40a17cc6fc60cbb4`).
Files are in `data/raw/`. Treat them as read-only; write results to `results/`.

| File | Contents |
|---|---|
| `sales_train_evaluation.csv` | Daily unit sales, one row per item and store, columns `d_1`..`d_1941`. **Use this one.** |
| `sales_train_validation.csv` | Same data, ending 28 days earlier (`d_1913`). Redundant. |
| `calendar.csv` | Maps `d_N` to dates; events and SNAP days per state |
| `sell_prices.csv` | Weekly price per item and store (6.8M rows) |
| `sample_submission.csv` | Kaggle format only. Not needed. |

Measured facts:

- 30,490 series: 3,049 items in 10 stores (CA 4, TX 3, WI 3).
- Sales run 2011-01-29 to 2016-05-22. The calendar runs to 2016-06-19.
- 66.9M units: FOODS 69%, HOUSEHOLD 22%, HOBBIES 9%.
- 68% of all daily values are zero.
- Demand pattern, from each series' first sale (ADI cut-off 1.32, CV² cut-off 0.49):
  intermittent 73%, lumpy 18%, smooth 6%, erratic 3%.

Traps:

- **Sales are not demand.** A zero may mean no demand or an empty shelf; M5 does not say.
- Zeros before a series' first sale usually mean the item was not yet on sale. Trim them.
- Stores are effectively closed on 25 December. Do not treat it as a normal low day.
- M5 has **no stock levels, lead times, costs, or service targets**. Those are our
  assumptions: keep them in one config file and label them as assumptions in every output.

## Approach

**Demo slice.** Work on one store (`CA_1`) and a small set of items covering all four
demand patterns, plus the store total. Scale up only if it improves the story.

**1. Forecasting methods**, simplest first. Every method must be compared with seasonal naive.

| Family | Methods |
|---|---|
| Baselines | Naive, seasonal naive (7 days), moving average |
| Classical | Exponential smoothing (ETS), ARIMA |
| Intermittent | Croston, SBA, TSB |
| Machine learning | scikit-learn gradient boosting with lags, price, calendar and SNAP features (LightGBM needs an extra system library on Mac) |
| Trap | Always zero, to expose measures that reward it |

**2. Evaluation.** 28-day horizon with rolling-origin backtests; never a random split.
Features may only use information available on the forecast date.

**3. Error metrics.** Show how the choice of metric can change the winner.

- WAPE = sum(|actual - forecast|) / sum(actual). Main business metric. Undefined if actuals sum to 0.
- MAE, RMSE, and bias (sum(forecast - actual) / sum(actual)).
- MASE / RMSSE: scaled, so comparable across items. RMSSE underlies the M5 score.
- MAPE: include only to show it fails when actuals are zero.
- Pinball loss for quantile forecasts (not built yet).
- On intermittent items, forecasting zero can win: here it has the best MASE. Always show bias alongside.

**4. Minimum stock.** Here "minimum stock" means the reorder point:
expected demand over lead time + safety stock. State the review policy used.

- Fixed days of cover
- Average/maximum rule: (max daily demand x max lead time) - (average x average)
- Normal approximation: z x sigma x sqrt(lead time)
- The same, with lead-time variability included
- Safety stock from forecast error instead of demand variability
- Empirical or bootstrapped quantile of lead-time demand (suits intermittent items)

Compare them in a simulation on held-out days: fill rate, stockout days, average stock.
Keep cycle service level and fill rate distinct; they are different targets.

**5. Presentation.** Streamlit app with Plotly charts. The views are a keyed segmented
control, not `st.tabs`: tabs jumped back to the first one when a control changed.

## Conventions

- Python in `.venv` (system Python is 3.9, Intel Mac, 16 GB RAM). Record dependencies in `requirements.txt`.
- Reusable logic goes in `src/`; notebooks and pages only call it.
- Do not load all series in long format by default (about 59M rows). Filter first.
- Fix random seeds. Each result must be reproducible with one command.
- Each concept gets a one-sentence plain-language explanation next to its chart.
- Never present numbers that did not come from a run, and never hide a method that loses.
- Do not commit `data/` or `.venv/`.
