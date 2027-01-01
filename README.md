# Walmart demand forecasting lab

An interactive app for studying demand forecasting on real Walmart sales (M5 dataset).
Compare ten forecasting methods, see how the choice of error measure changes the winner,
and test six ways to set a minimum stock.

**[Open the live app](https://walmart-forecast-lab.streamlit.app)**: nothing to install. If it is asleep,
click "Yes, get this app back up!" and wait about a minute.

![Forecasts for the whole store compared with actual sales](docs/forecast.png)

## What it shows

**A good model beats the simple benchmark.** For the whole store, machine learning misses by
5.3% of sales (WAPE), against 9.4% for repeating last week.

**The error measure can pick a useless winner.** For products that sell only now and then,
forecasting zero every day gets the best MASE, yet you would never order any stock.

![Always zero wins on MASE for intermittent products](docs/error.png)

**The textbook stock formula can fall short.** For one product with irregular sales, a 7-day
lead time and a 95% service target, it serves 83% of demand. Replaying past sales serves 95%,
with 36 units in stock on average instead of 24. Lead times and targets are assumptions, and
the service target is the chance of not running out per order, not the share of demand served.

![Six minimum stock rules compared](docs/stock.png)

## Run it on your computer

You need [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/)
3.9 to 3.14. You do not need to download the sales data: the calculated results are included.

On macOS or Linux:

```bash
git clone https://github.com/valent-bcn/forecast-walmart.git
cd forecast-walmart
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

On Windows:

```powershell
git clone https://github.com/valent-bcn/forecast-walmart.git
cd forecast-walmart
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

The app opens in your browser at http://localhost:8501.

## Recalculate the results

Only needed if you change a method or a setting in `src/config.py`.
The download is 48 MB, and the run took about 4 minutes on a 12-core laptop.

```bash
mkdir -p data/raw
curl -fL -o data/raw/m5.zip "https://zenodo.org/records/12636070/files/m5-forecasting-accuracy.zip?download=1"
unzip data/raw/m5.zip -d data/raw
.venv/bin/python run.py
```

## What is inside

| Path | Contents |
|---|---|
| `app.py` | The Streamlit app |
| `run.py` | Runs every forecast and simulation, writes `results/results.json` |
| `src/config.py` | All settings and assumptions |
| `src/methods.py` | Forecasting methods |
| `src/metrics.py` | Error measures |
| `src/inventory.py` | Minimum stock rules and the simulation |
| `tests/test_app.py` | Opens the app in 52 configurations |

## Limits

M5 contains sales, not demand, and has no stock levels or lead times. The inventory part
uses assumed lead times and service levels. Results cover one store (CA_1).

Data: M5 Forecasting Accuracy, Kaggle, via [Zenodo](https://zenodo.org/records/12636070) (listed as CC BY 4.0).
