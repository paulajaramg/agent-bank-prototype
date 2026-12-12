"""
hc_audit.py — complementary fairness audit on Home Credit Default Risk (Kaggle).
Purpose: the Taiwan data only allows auditing sex, age and education. Home Credit adds income type
(e.g. pensioner, state servant), occupation, income and a regional rating (closest analogue to a
socioeconomic classification of where people live).
Usage: python hc_audit.py application_train.csv     Outputs: results/hc_audit.json, results/hc_fairness.png
"""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from fairlearn.metrics import MetricFrame, selection_rate, false_positive_rate, false_negative_rate
SEED = 42

df = pd.read_csv(sys.argv[1])
df = df[df["CODE_GENDER"] != "XNA"].copy()
# Audit attributes (kept OUT of the model)
df["income_type"] = df["NAME_INCOME_TYPE"].where(df["NAME_INCOME_TYPE"].isin(
    ["Working", "Commercial associate", "Pensioner", "State servant"]), "Other")
df["occupation"] = df["OCCUPATION_TYPE"].fillna("Not reported")
df["region_rating"] = "rating " + df["REGION_RATING_CLIENT"].astype(str)
df["income_quintile"] = pd.qcut(df["AMT_INCOME_TOTAL"], 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]).astype(str)
df["sex"] = df["CODE_GENDER"].map({"F": "female", "M": "male"})
df["age_group"] = pd.cut(-df["DAYS_BIRTH"] / 365.25, [0, 30, 45, 200], labels=["<=30", "31-45", "46+"]).astype(str)
df["education"] = df["NAME_EDUCATION_TYPE"]

EXCLUDE = {"SK_ID_CURR", "TARGET", "DAYS_BIRTH", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
           "AMT_INCOME_TOTAL", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "DAYS_EMPLOYED"}  # DAYS_EMPLOYED flags pensioners
FEATURES = [c for c in df.select_dtypes("number").columns if c not in EXCLUDE]

train, test = train_test_split(df, test_size=0.3, stratify=df["TARGET"], random_state=SEED)
train, val = train_test_split(train, test_size=0.2, stratify=train["TARGET"], random_state=SEED)
model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      eval_metric="logloss", random_state=SEED, n_jobs=2)
model.fit(train[FEATURES], train["TARGET"])
pv = model.predict_proba(val[FEATURES])[:, 1]; yv = val["TARGET"].values
grid = np.linspace(0.01, 0.5, 197)
thr = float(grid[np.argmax([((pv >= t) & (yv == 1)).sum() / (yv == 1).sum() - ((pv >= t) & (yv == 0)).sum() / (yv == 0).sum() for t in grid])])
p = model.predict_proba(test[FEATURES])[:, 1]; y = test["TARGET"].values; yp = (p >= thr).astype(int)
auc = roc_auc_score(y, p)
print(f"rows={len(df)} features={len(FEATURES)} AUC={auc:.3f} threshold={thr:.3f}")

metrics = {"n": lambda a, b: len(a), "actual_default_rate": lambda a, b: a.mean(),
           "approval_rate": lambda a, b: 1 - selection_rate(a, b),
           "wrongly_declined_rate": false_positive_rate, "missed_default_rate": false_negative_rate}
out = {"auc": auc, "threshold": thr, "n_test": int(len(test)), "features_used": len(FEATURES), "audit": {}}
for attr in ["income_type", "occupation", "region_rating", "income_quintile", "sex", "age_group", "education"]:
    g = test[attr]; keep = g.map(g.value_counts()).values >= 300
    mf = MetricFrame(metrics=metrics, y_true=y[keep], y_pred=yp[keep], sensitive_features=g[keep])
    bg = mf.by_group.round(4)
    out["audit"][attr] = {"by_group": bg.to_dict(orient="index"),
                          "gap_wrongly_declined": float(bg["wrongly_declined_rate"].max() - bg["wrongly_declined_rate"].min()),
                          "gap_approval": float(bg["approval_rate"].max() - bg["approval_rate"].min())}
    print(f"\n{attr}\n", bg[["n", "actual_default_rate", "approval_rate", "wrongly_declined_rate"]].to_string())

# Proxy analysis: can the model's own inputs recover excluded attributes?
proxy = {}
for name, target in [("pensioner", train["income_type"] == "Pensioner"), ("region_rating_3", train["region_rating"] == "rating 3"),
                     ("female", train["sex"] == "female")]:
    yt = {"pensioner": test["income_type"] == "Pensioner", "region_rating_3": test["region_rating"] == "rating 3",
          "female": test["sex"] == "female"}[name]
    clf = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=SEED, n_jobs=2)
    clf.fit(train[FEATURES], target.astype(int))
    a = roc_auc_score(yt.astype(int), clf.predict_proba(test[FEATURES])[:, 1])
    top = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False).head(3).round(3).to_dict()
    proxy[name] = {"auc": float(a), "top_features": top}; print("proxy", name, round(a, 3), top)
out["proxy"] = proxy
json.dump(out, open("results/hc_audit.json", "w"), indent=2, default=float)

# Figure: wrongly declined rate by income type and region rating
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, attr, title in [(axes[0], "income_type", "By type of income"), (axes[1], "region_rating", "By regional rating")]:
    s = pd.DataFrame(out["audit"][attr]["by_group"]).T["wrongly_declined_rate"].sort_values()
    ax.barh(s.index, s.values, color="#2f6fa8"); ax.set_title(title); ax.set_xlabel("Share of good payers wrongly declined")
    for i, v in enumerate(s.values): ax.text(v + 0.003, i, f"{v:.0%}", va="center")
for a in axes: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("results/hc_fairness.png", dpi=200)
print("saved results/hc_audit.json and results/hc_fairness.png")
