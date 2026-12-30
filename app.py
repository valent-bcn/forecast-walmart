"""Interactive page. Run with: streamlit run app.py
It only reads results/results.json, so it works without the raw M5 data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Walmart demand forecasting lab", page_icon=":material/monitoring:", layout="wide")

METHODS = {
    "ml": ("Machine learning", "One gradient boosting model learns from all 3,049 items at once: past sales, price, calendar and food-stamp (SNAP) days."),
    "ets": ("Exponential smoothing", "Tracks level, trend and weekly rhythm, trusting recent days more."),
    "arima": ("Seasonal ARIMA", "Learns how today depends on yesterday and on the same day last week."),
    "tsb": ("Teunter-Syntetos-Babai (TSB)", "For occasional sales: smooths sale size and the daily chance of a sale, so fading items fade out."),
    "sba": ("Syntetos-Boylan Approximation (SBA)", "Croston's method with a small cut, because the original tends to forecast too high."),
    "croston": ("Croston", "For occasional sales: forecasts sale size and the gap between sales separately."),
    "ma28": ("28-day average", "The average of the last four weeks, repeated."),
    "snaive": ("Same as last week", "Repeats the last seven days. The benchmark every method should beat."),
    "naive": ("Same as yesterday", "Repeats the last day."),
    "zero": ("Always zero", "Forecasts nothing, ever. Included to expose error measures that reward it."),
}
# How each method works: explanation, formula, what the symbols mean, settings used.
# Keep in step with src/methods.py and src/config.py.
DETAILS = {
    "ml": ("Builds 200 small decision trees, one after another. Each new tree corrects what the previous ones got wrong. "
           "Training minimizes the **Poisson loss**, not squared error, because it suits counts: whole numbers, never "
           "negative, often zero.",
           r"\hat y = \exp\Big(b + \eta\sum_{k=1}^{200} tree_k(x)\Big) \qquad loss = \hat y - y\,\ln \hat y",
           "ŷ is the forecast, y the actual sales, x the inputs, b a starting value and η = 0.06 how much each tree counts.",
           "Inputs: sales 28, 35, 42 and 364 days earlier; 7, 28 and 90-day averages and the share of days without sales, all "
           "at least 28 days old; price; weekday, day, month, events and SNAP days; department. Trained on the last 365 days. "
           "The whole-store forecast is the sum of all products."),
    "ets": ("Keeps three running estimates: the current level, the trend and the weekly pattern. Each new day adjusts them a "
            "little, so older days count less and less. The trend flattens out over time.",
            r"\hat y_{t+h} = level_t + (\phi + \phi^2 + \dots + \phi^h)\,trend_t + weekday_{t+h}",
            "h is the number of days ahead and φ, up to 1, is how quickly the trend fades.",
            "Additive damped trend and additive 7-day pattern. The weights are fitted on the last 365 days. Negative forecasts become zero."),
    "arima": ("Starts from yesterday plus the change seen a week ago, then corrects using its recent errors.",
              r"\begin{aligned}y_t =\;& y_{t-1} + y_{t-7} - y_{t-8}\\ &+ e_t + \theta e_{t-1} + \Theta e_{t-7} + \theta\Theta e_{t-8}\end{aligned}",
              "e is the error made on each day. θ and Θ are the weights given to yesterday's error and to last week's.",
              "Order (0,1,1)(0,1,1) with a 7-day season, the same for every product. The weights are fitted on the last 365 days. Negative forecasts become zero."),
    "tsb": ("Made for products that sell only now and then. It tracks two things: the chance of a sale on any day, updated every "
            "day, and the usual size of a sale, updated only when one happens. If a product stops selling, its forecast fades.",
            r"\hat y = p \times z \qquad p \leftarrow p + \beta\,(sale - p) \qquad z \leftarrow z + \alpha\,(y - z)",
            "p is the chance of a sale, z the size of a sale, and sale is 1 on days with sales and 0 otherwise.",
            "α = 0.1 and β = 0.05, using the last 365 days. The forecast is the same for all 28 days."),
    "sba": ("Croston's method divides two averages, which tends to give forecasts that are too high. This version lowers the result by 5%.",
            r"\hat y = \Big(1 - \frac{\alpha}{2}\Big)\,\frac{z}{g}",
            "z is the smoothed size of a sale and g the smoothed number of days between sales.",
            "α = 0.1, using the last 365 days. The forecast is the same for all 28 days."),
    "croston": ("Made for products that sell only now and then. It smooths the size of each sale and the gap between sales "
                "separately, then divides them. It updates only when there is a sale, so it does not react when a product stops selling.",
                r"\hat y = \frac{z}{g} \qquad z \leftarrow z + \alpha\,(y - z) \qquad g \leftarrow g + \alpha\,(gap - g)",
                "z is the smoothed size of a sale and g the smoothed number of days between sales.",
                "α = 0.1, using the last 365 days. The forecast is the same for all 28 days."),
    "ma28": ("Adds up the last 28 days and divides by 28. It ignores the weekly pattern.",
             r"\hat y = \frac{1}{28}\sum_{i=0}^{27} y_{t-i}", "y is the actual sales on each day.",
             "The forecast is the same for all 28 days."),
    "snaive": ("Copies the last seven days and repeats them four times. A method that cannot beat this adds no value.",
               r"\hat y_{t+h} = y_{t+h-7k}", "h is the number of days ahead and k the number of weeks to go back to reach a known day.",
               "Nothing to fit."),
    "naive": ("Takes the last known day and repeats it for 28 days, so one unusual day distorts the whole forecast.",
              r"\hat y_{t+h} = y_t", "y with subscript t is the last known day.", "Nothing to fit."),
    "zero": ("Always forecasts zero. It is a trap, not a real option: it shows which error measures can be fooled.",
             r"\hat y = 0", "", "Nothing to fit."),
}
METRICS = {
    "wape": ("WAPE", True, "Total size of the misses divided by total sales. Large sellers count more.", r"\frac{\sum|actual-forecast|}{\sum actual}"),
    "bias": ("Bias", True, "Whether forecasts run high (+) or low (−) overall. Closest to zero is best.", r"\frac{\sum(forecast-actual)}{\sum actual}"),
    "mae": ("MAE", False, "The average miss per day, in units.", r"mean\,|actual-forecast|"),
    "rmse": ("RMSE", False, "Like MAE, but large misses weigh much more.", r"\sqrt{mean\,(actual-forecast)^2}"),
    "mase": ("MASE", False, "The average miss relative to a 'same as yesterday' forecast on past data. Below 1 is better than that.", r"\frac{MAE}{MAE_{naive,\,past}}"),
    "rmsse": ("RMSSE", False, "The squared version of MASE. The official M5 score is built on it.", r"\frac{RMSE}{RMSE_{naive,\,past}}"),
    "mape": ("MAPE", True, "The average percentage miss. It cannot be calculated on days with zero sales, so those days are skipped.", r"mean\,\frac{|actual-forecast|}{actual}"),
}
RULES = {
    "cover": ("Days of cover", "Average demand over the lead time, plus 7 extra days. Ignores the service level."),
    "avgmax": ("Worst case", "Highest daily demand × longest lead time. Ignores the service level."),
    "normal": ("Textbook formula", "Average demand over the lead time + z × demand variation × √lead time."),
    "normal_lt": ("Textbook + late deliveries", "The textbook formula, also allowing for lead times that vary."),
    "fcst_err": ("Forecast-based", "A 28-day average forecast, updated daily, with safety stock sized from its own past errors."),
    "quantile": ("Replay history", "Samples many lead-time periods from the past year and covers the chosen share of them."),
}
PATTERNS = {
    "smooth": "sells most days, in steady amounts",
    "erratic": "sells most days, in very uneven amounts",
    "intermittent": "many days without a sale, steady amounts",
    "lumpy": "many days without a sale, very uneven amounts",
}
COLORS = ["#257de0", "#f47230", "#00b894"]
GREY = "#8a8a8a"


@st.cache_data
def load(mtime):
    return json.loads(Path("results/results.json").read_text())


path = Path("results/results.json")
if not path.exists():
    st.error("No results yet. Run `python run.py` first.")
    st.stop()
R = load(path.stat().st_mtime)
ITEMS = {i["key"]: i for i in R["items"]}


def item_label(k):
    i = ITEMS[k]
    return i["name"] if k == "total" else f'{i["name"]} · {i["pattern"]}'


def fmt(metric, v):
    if v is None:
        return "n/a"
    if metric == "bias":
        return f"{v:+.1%}"
    return f"{v:.1%}" if METRICS[metric][1] else f"{v:,.2f}"


def style(fig, height, **kw):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=16, b=8), hovermode=kw.pop("hovermode", "x unified"),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **kw)
    return fig


def best(board, metric):
    vals = {m: (abs(x[metric]) if metric == "bias" else x[metric]) for m, x in board.items() if x[metric] is not None}
    return min(vals, key=vals.get) if vals else None


st.title("Walmart demand forecasting lab")
st.write("Compare ways to forecast sales, measure the error and set a minimum stock, on real sales from one California store.")
st.caption("Product names are anonymized: a code such as FOODS_3_400 shows only the category (food), the department (3) and an item number (400).")

# Starting choices. Writing them back on every run keeps them when the reader changes view.
DEFAULTS = dict(view="Forecast", fc_item="total", fc_methods=["ml", "snaive"], err_group="intermittent", err_metric="wape",
                inv_item=R["items"][-1]["key"], inv_lead=7, inv_sl=0.95, inv_rule="normal")
for k, v in DEFAULTS.items():
    cur = st.session_state.get(k)
    st.session_state[k] = v if cur is None else cur

view = st.segmented_control("View", ["Forecast", "Error", "Minimum stock", "Data and method"], key="view",
                            label_visibility="collapsed") or "Forecast"

if view == "Forecast":
    a, b = st.columns([1, 2])
    key = a.selectbox("Product", list(ITEMS), format_func=item_label, key="fc_item")
    picks = b.multiselect("Methods (up to 3)", list(METHODS), max_selections=3,
                          format_func=lambda m: METHODS[m][0], key="fc_methods")
    it = ITEMS[key]
    if key != "total":
        st.caption(f'{it["pattern"].capitalize()}: {PATTERNS[it["pattern"]]}. No sales on {it["zero"]:.0%} of the test days.')
    dates = pd.date_range(R["start"], periods=len(it["hist"]))
    test = pd.date_range(R["test_start"], periods=R["horizon"] * R["folds"])
    fig = go.Figure(go.Scatter(x=dates, y=it["hist"], name="Actual sales", line=dict(color=GREY, width=1.5)))
    for c, m in zip(COLORS, picks):
        fig.add_scatter(x=test, y=it["fc"][m], name=METHODS[m][0], line=dict(color=c, width=2),
                        hovertemplate="%{y:,.1f}")
    for f in range(R["folds"]):
        fig.add_vline(x=test[f * R["horizon"]], line=dict(color=GREY, width=1, dash="dot"))
    st.plotly_chart(style(fig, 430, yaxis=dict(title="Units per day", rangemode="tozero")), use_container_width=True, key="fc_chart")
    st.caption("At each dotted line the method forecasts the next 28 days using only what was known before it.")
    if picks:
        st.subheader("How each method works")
        for m in picks:
            x, (how, formula, symbols, setup) = R["board"][key][m], DETAILS[m]
            with st.container(border=True):
                score, text = st.columns([1, 3], gap="medium")
                score.metric(f"{METHODS[m][0]}: WAPE", fmt("wape", x["wape"]))
                score.caption(f'Bias {fmt("bias", x["bias"])}')
                text.write(how)
                text.latex(formula)
                if symbols:
                    text.caption(symbols)
                text.caption(f"**Settings used here:** {setup}")
    else:
        st.info("Choose at least one method.")

if view == "Error":
    a, b = st.columns([1, 2])
    groups = ["intermittent", "lumpy", "erratic", "smooth"] + list(ITEMS)
    g = a.selectbox("Products", groups, key="err_group",
                    format_func=lambda k: f'{R["n"][k]} {k} products' if k in PATTERNS else item_label(k))
    metric = b.segmented_control("Error measure", list(METRICS), format_func=lambda m: METRICS[m][0],
                                 key="err_metric") or "wape"
    board = R["board"][g]
    win = best(board, metric)
    left, right = st.columns([3, 2], gap="large")
    with left:
        rows = [(m, x[metric]) for m, x in board.items() if x[metric] is not None]
        rows.sort(key=lambda r: abs(r[1]) if metric == "bias" else r[1], reverse=True)
        fig = go.Figure(go.Bar(x=[v for _, v in rows], y=[METHODS[m][0] for m, _ in rows], orientation="h",
                               marker=dict(color=[COLORS[0] if m == win else "#a9b4c0" for m, _ in rows], cornerradius=4),
                               text=[fmt(metric, v) for _, v in rows], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{text}<extra></extra>"))
        fig = style(fig, 430, hovermode="closest", bargap=0.3, showlegend=False)
        fig.update_layout(margin=dict(l=8, r=60, t=16, b=8))
        fig.update_xaxes(tickformat=".0%" if METRICS[metric][1] else None)
        st.plotly_chart(fig, use_container_width=True, key="err_chart")
    with right:
        if win:
            st.subheader(f"{METHODS[win][0]} has the lowest {METRICS[metric][0]}")
        st.write(METRICS[metric][2])
        st.latex(METRICS[metric][3])
        if win == "zero":
            st.warning("Forecasting nothing wins here. This measure rewards the most common day, and most days have no "
                       "sales. Its bias is −100%: you would never order any stock.")
        if metric == "mape" and board["ml"]["mape_undefined"] > 0:
            st.warning(f'MAPE ignores {board["ml"]["mape_undefined"]:.0%} of these days because sales were zero.')
    st.subheader("The best method depends on the measure")
    tbl = pd.DataFrame([{"Measure": METRICS[m][0], "Best method": METHODS[w][0], "Score": fmt(m, board[w][m]),
                         "Its bias": fmt("bias", board[w]["bias"])}
                        for m in METRICS if (w := best(board, m))])
    st.dataframe(tbl, hide_index=True, width="stretch")

    st.subheader("Try it yourself")
    st.write("Change the numbers and see how each measure reacts.")
    a, b = st.columns([2, 3], gap="large")
    ed = a.data_editor(pd.DataFrame({"Actual": [10.0, 0, 4, 1, 25], "Forecast": [8.0, 2, 4, 3, 15]}),
                       num_rows="dynamic", width="stretch", key="toy").dropna()
    if len(ed):
        ac, e = ed["Actual"].to_numpy(), (ed["Forecast"] - ed["Actual"]).to_numpy()
        nz = ac != 0
        toy = {"wape": abs(e).sum() / ac.sum() if ac.sum() > 0 else None, "bias": e.sum() / ac.sum() if ac.sum() > 0 else None,
               "mae": abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()), "mape": (abs(e[nz]) / abs(ac[nz])).mean() if nz.any() else None}
        cols = b.columns(3) + b.columns(3)
        for c, (m, v) in zip(cols, toy.items()):
            c.metric(METRICS[m][0], fmt(m, v))

if view == "Minimum stock":
    st.write("Minimum stock is the level that triggers a new order. Too low loses sales, too high ties up stock. "
             "Each rule uses only past data and is run day by day through one year.")
    a, b, c = st.columns(3, gap="medium")
    ikey = a.selectbox("Product", [k for k in ITEMS if k != "total"], format_func=item_label, key="inv_item")
    L = b.select_slider("Average lead time (days)", R["lead_times"], key="inv_lead")
    sl = c.select_slider("Target service level", R["service"], format_func=lambda v: f"{v:.0%}", key="inv_sl")
    res = R["stock"][ikey][str(L)][str(sl)]
    rule = st.segmented_control("Highlight a rule", list(RULES), format_func=lambda r: RULES[r][0],
                                key="inv_rule") or "normal"
    x = res[rule]
    st.caption(RULES[rule][1])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Average minimum" if rule == "fcst_err" else "Minimum stock", f'{x["min"]:,.0f} units')
    m2.metric("Demand served", f'{x["fill"]:.1%}')
    m3.metric("Days with lost sales", f'{x["lost_days"]:,.0f} of 365')
    m4.metric("Average stock held", f'{x["stock"]:,.0f} units')

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Stock held against demand served")
        rows = [dict(rule=RULES[r][0], stock=v["stock"], fill=v["fill"], sel=r == rule) for r, v in res.items()]
        rows.sort(key=lambda r: r["stock"])
        fig = go.Figure()
        for title, field, f in (("Average stock held (units)", "stock", "{:,.0f}"), ("Demand served", "fill", "{:.1%}")):
            ax = "" if field == "stock" else "2"
            fig.add_bar(x=[r[field] for r in rows], y=[r["rule"] for r in rows], orientation="h", xaxis="x" + ax,
                        marker=dict(color=[COLORS[0] if r["sel"] else "#a9b4c0" for r in rows], cornerradius=4),
                        text=[f.format(r[field]) for r in rows], textposition="auto",
                        hovertemplate="%{y}: %{text}<extra></extra>")
        fig = style(fig, 380, hovermode="closest", showlegend=False, bargap=0.3, barmode="overlay",
                    xaxis=dict(domain=[0, 0.47], title="Average stock (units)", showticklabels=False),
                    xaxis2=dict(domain=[0.53, 1], title="Demand served", showticklabels=False, range=[0, 1]))
        st.plotly_chart(fig, use_container_width=True, key="inv_bars")
    with right:
        st.subheader("Stock day by day")
        days = pd.date_range(R["sim_start"], periods=len(x["path"]))
        s = x["s"] if isinstance(x["s"], list) else [x["s"]] * len(days)
        fig = go.Figure()
        fig.add_scatter(x=days, y=x["path"], name="Closing stock", line=dict(color=COLORS[0], width=2, shape="hv"))
        fig.add_scatter(x=days, y=s, name="Minimum stock", line=dict(color=COLORS[1], width=2))
        st.plotly_chart(style(fig, 380, yaxis=dict(title="Units", rangemode="tozero")), use_container_width=True, key="inv_path")
        st.caption(f"First {len(days)} days of one simulated run. The other figures average 20 runs of the full year.")
    st.info(f'M5 has no lead times or stock levels, so these are assumptions: lead times vary by about '
            f'{R["lead_cv"]:.0%} around the average, each order covers about {R["order_days"]} days, and unmet demand is lost. '
            "The target is the chance of not running out per order cycle, which is not the same as demand served.")

if view == "Data and method":
    st.subheader("The data")
    st.write("M5 holds daily unit sales for 3,049 Walmart products in 10 stores, from January 2011 to May 2016. "
             f'This page uses store {R["store"]}.')
    n = sum(R["counts"].values())
    st.dataframe(pd.DataFrame([{"Pattern": p.capitalize(), "Meaning": d, "Share of store products": f'{R["counts"][p] / n:.0%}'}
                               for p, d in PATTERNS.items()]), hide_index=True, width="stretch")
    st.caption(f"Based on the {n:,} products with at least two years of history that were still selling when the held-out year began.")
    st.subheader("How the comparison works")
    st.markdown(f"""
- **Forecasts:** four blocks of 28 days, {R["test_start"]} to {R["end"]}. Each forecast sees only earlier days.
- **Christmas Day:** the store is closed, so methods see the same weekday one week earlier instead of a zero.
- **Products:** 50 per pattern for the error comparison: 48 chosen at random, plus the two you can explore.
- **Stock rules:** calculated from the year before {R["sim_start"]}, then simulated over the year after it.
""")
    st.subheader("What to keep in mind")
    st.markdown("""
- **Sales are not demand.** A run of zeros may be an empty shelf. M5 does not say which.
- Model settings are sensible defaults, not tuned. A tuned model could change the ranking.
- One store and eight showcase products illustrate the ideas. They do not prove that one method is best everywhere.
""")
    st.caption("Data: M5 Forecasting Accuracy, Kaggle, via Zenodo record 12636070 (CC BY 4.0). Results here are derived from it.")
