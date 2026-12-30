"""Opens the app in many configurations and fails on any error. Run: python tests/test_app.py"""
import itertools, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
import json
from streamlit.testing.v1 import AppTest

R = json.load(open("results/results.json"))
items = [i["key"] for i in R["items"]]
rules = list(next(iter(R["stock"][items[1]]["7"].values())))
methods = list(R["board"]["total"])
metrics = ["wape", "bias", "mae", "rmse", "mase", "rmsse", "mape"]
groups = ["intermittent", "lumpy", "erratic", "smooth"] + items
n = 0
views = ["Forecast", "Error", "Minimum stock", "Data and method"]
for k, (v, g) in enumerate(itertools.product(views, groups)):
    at = AppTest.from_file(os.path.abspath("app.py"), default_timeout=60)
    s = at.session_state
    s["view"] = v
    s["fc_item"], s["err_group"], s["err_metric"] = items[k % len(items)], g, metrics[k % len(metrics)]
    s["fc_methods"] = [] if k == 0 else [methods[(k + j) % len(methods)] for j in range(3)]
    s["inv_item"], s["inv_rule"] = items[1:][k % (len(items) - 1)], rules[k % len(rules)]
    s["inv_lead"] = R["lead_times"][k % 4]
    s["inv_sl"] = R["service"][k % 5]
    at.run()
    assert not at.exception, (dict(k=k, view=v, group=g), [e.value for e in at.exception])
    n += 1
print(n, "configurations opened without errors")
