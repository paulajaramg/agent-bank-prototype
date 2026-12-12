"""
run_pipeline.py — trains the agents on the UCI data, evaluates them and saves results + figures.
Usage:  python run_pipeline.py "default of credit card clients.xls"
Outputs: results/metrics.json, results/cases.json, results/*.png, artifacts/agents.joblib
"""
import sys, json, pathlib
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from agents import (load_data, split, FEATURES, PredictionAgent, ExplanationAgent,
                    FairnessAuditAgent, RoutingAgent, SEED)

out = pathlib.Path("results"); out.mkdir(exist_ok=True)
pathlib.Path("artifacts").mkdir(exist_ok=True)
NAVY, BLUE, ORANGE, GREY = "#14213d", "#2f6fa8", "#e08a3c", "#9aa3b2"

df = load_data(sys.argv[1])
train, val, test = split(df)
print(f"rows={len(df)}  default rate={df['default'].mean():.3f}  train/val/test={len(train)}/{len(val)}/{len(test)}")

# 1. Prediction
pa = PredictionAgent().fit(train, val)
perf = pa.evaluate(test)
p_test = pa.predict(test)
print("performance", json.dumps(perf, indent=1))

# 2. Explanation
ea = ExplanationAgent(pa)
sv = ea.shap_values(test)
importance = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)

# 3. Fairness audit + proxy analysis
fa = FairnessAuditAgent()
fair, flags = fa.audit(test, p_test, pa.threshold)
proxies = fa.proxy_analysis(train, test)
# Flag only the strongest proxy (top feature) of each attribute that the model inputs can predict above AUC 0.60
proxy_feats = [next(iter(a["top_features"])) for a in proxies.values() if a["auc"] > 0.60]
print("fairness flags", flags); print("proxy analysis", proxies)

# 4. Routing on the whole test set
ra = RoutingAgent(pa.threshold, proxy_features=proxy_feats)
routes, decisions = [], []
for i in range(len(test)):
    row = test.iloc[i]
    factors = ea.top_factors(row) if p_test[i] >= pa.threshold else []
    d, r = ra.route(p_test[i], factors)
    decisions.append(d); routes.append(r)
routes = np.array(routes); human = np.char.startswith(routes.astype(str), "human")
y = test["default"].values; correct = ((p_test >= pa.threshold).astype(int) == y)
routing = {"share_to_human": float(human.mean()),
           "accuracy_automatic": float(correct[~human].mean()),
           "accuracy_routed": float(correct[human].mean()),
           "reasons": pd.Series(routes).value_counts().to_dict()}
# Impact simulation: reviewer workload vs. accuracy for different uncertainty bands
band_sim = []
for b in (0.02, 0.05, 0.10, 0.15):
    h = np.abs(p_test - pa.threshold) < b
    band_sim.append({"band": b, "share_to_human": float(h.mean()),
                     "accuracy_automatic": float(correct[~h].mean()) if (~h).any() else None})
routing["band_simulation"] = band_sim
print("routing", routing)

# Example cases for the presentation and the user validation
rng = np.random.RandomState(SEED)
declined_idx = np.where(p_test >= pa.threshold)[0]
cases = []
for i in rng.choice(declined_idx, size=min(6, len(declined_idx)), replace=False):
    row = test.iloc[i]
    f = ea.top_factors(row); cf = ea.counterfactual(row)
    cases.append({"ID": int(row["ID"]), "probability": float(p_test[i]), "route": routes[i],
                  "factors": [(a, b, round(c, 3)) for a, b, c in f], "counterfactual": cf,
                  "text": ea.text(row, f, cf), "actual_default": int(row["default"])})

json.dump({"performance": perf, "fairness": fair, "flags": flags, "proxies": proxies,
           "routing": routing, "shap_importance": importance.round(4).to_dict()},
          open(out / "metrics.json", "w"), indent=2, default=float)
json.dump(cases, open(out / "cases.json", "w"), indent=2, default=float)
joblib.dump({"pa": pa, "proxy_features": proxy_feats, "test": test, "p_test": p_test}, "artifacts/agents.joblib")

# ---------------- figures
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
# Calibration
fig, ax = plt.subplots(figsize=(6, 5))
for name, col in [("baseline", GREY), ("model", BLUE)]:
    fp, mp = calibration_curve(y, pa.predict(test, name), n_bins=10, strategy="quantile")
    ax.plot(mp, fp, "o-", color=col, label="Logistic regression" if name == "baseline" else "Gradient boosting")
ax.plot([0, 1], [0, 1], "--", color="#cccccc"); ax.set_xlabel("Predicted probability of default"); ax.set_ylabel("Observed default rate")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=200); plt.close(fig)
# SHAP importance
fig, ax = plt.subplots(figsize=(7, 5))
top = importance.head(8)[::-1]; ax.barh(top.index, top.values, color=BLUE)
ax.set_xlabel("Mean |SHAP value| (log-odds)"); fig.tight_layout(); fig.savefig(out / "shap_importance.png", dpi=200); plt.close(fig)
# Fairness bars
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
for ax, attr in zip(axes, ["sex_label", "age_group"]):
    bg = pd.DataFrame(fair[attr]["by_group"])[["approval_rate", "wrongly_declined_rate"]]
    bg.plot.bar(ax=ax, color=[BLUE, ORANGE], rot=0, legend=(attr == "sex_label"))
    ax.set_title("By sex" if attr == "sex_label" else "By age group"); ax.set_xlabel("")
axes[0].legend(["Approval rate", "Wrongly declined rate"], frameon=False)
fig.tight_layout(); fig.savefig(out / "fairness.png", dpi=200); plt.close(fig)
print("saved results/ and artifacts/")
