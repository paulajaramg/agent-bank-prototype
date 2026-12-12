"""
agents.py — Explainable, human-in-the-loop credit risk assistant (MDSSBO-201 project).

Use case: credit-line reviews (e.g. limit-increase requests) for EXISTING credit card customers.
Data: "Default of Credit Card Clients" (Yeh & Lien, 2009; UCI Machine Learning Repository).

Four agents:
  1. PredictionAgent   – probability of default: logistic regression baseline vs. gradient boosting (XGBoost)
  2. ExplanationAgent  – SHAP factors, a simple counterfactual and a plain-language text built ONLY from those factors
  3. FairnessAuditAgent– group metrics by sex and age, plus a proxy analysis (protected attributes are NOT model inputs)
  4. RoutingAgent      – sends uncertain cases, and declines that rely on proxy-flagged features, to a human reviewer
"""
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from sklearn.model_selection import train_test_split, cross_val_predict
from xgboost import XGBClassifier
from fairlearn.metrics import MetricFrame, selection_rate, false_positive_rate, false_negative_rate

SEED = 42
PAY_STATUS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURES = ["LIMIT_BAL"] + PAY_STATUS + BILL + PAYAMT          # behavioural features only
PROTECTED = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]               # kept out of the model, used for auditing
MONTH_NAMES = {1: "September", 2: "August", 3: "July", 4: "June", 5: "May", 6: "April"}  # 2005, per the dataset


# ------------------------------------------------------------------ data
def load_data(path):
    """Reads the UCI file (.xls, header on the 2nd row) or a .csv with the same columns."""
    if str(path).lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)
    df = df.rename(columns={"default payment next month": "default", "PAY_0": "PAY_1"})
    # Undocumented codes are grouped into "other", as is common practice for this dataset
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    df["age_group"] = pd.cut(df["AGE"], [0, 30, 45, 200], labels=["<=30", "31-45", "46+"]).astype(str)
    df["sex_label"] = df["SEX"].map({1: "male", 2: "female"})
    # Education is the only socioeconomic indicator in the data (no income, occupation or estrato)
    df["education_label"] = df["EDUCATION"].map({1: "graduate school", 2: "university", 3: "high school", 4: "other"})
    df["sex_x_age"] = df["sex_label"] + " " + df["age_group"]          # intersectional groups
    return df


def split(df):
    train, test = train_test_split(df, test_size=0.2, stratify=df["default"], random_state=SEED)
    train, val = train_test_split(train, test_size=0.25, stratify=train["default"], random_state=SEED)
    return train, val, test   # 60 / 20 / 20


# ------------------------------------------------------------------ 1. prediction
class PredictionAgent:
    def __init__(self):
        self.baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.8, eval_metric="logloss", random_state=SEED)
        self.threshold = 0.5

    def fit(self, train, val):
        X, y = train[FEATURES], train["default"]
        self.baseline.fit(X, y)
        self.model.fit(X, y)
        # Decision threshold chosen on the validation set (Youden's J), never on the test set
        p = self.model.predict_proba(val[FEATURES])[:, 1]
        grid = np.linspace(0.05, 0.95, 181)
        yv = val["default"].values
        j = [((p >= t) & (yv == 1)).sum() / max(1, (yv == 1).sum())
             - ((p >= t) & (yv == 0)).sum() / max(1, (yv == 0).sum()) for t in grid]
        self.threshold = float(grid[int(np.argmax(j))])
        return self

    def predict(self, X, which="model"):
        m = self.model if which == "model" else self.baseline
        return m.predict_proba(X[FEATURES].astype(float))[:, 1]

    def evaluate(self, test):
        y = test["default"].values
        out = {}
        for name in ["baseline", "model"]:
            p = self.predict(test, name)
            out[name] = {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
                         "accuracy": accuracy_score(y, p >= self.threshold)}
        out["threshold"] = self.threshold
        out["base_rate"] = float(y.mean())
        return out


# ------------------------------------------------------------------ 2. explanation
def _months(n):
    return f"{n} month" if n == 1 else f"{n} months"


def describe(feature, value, who="you"):
    """Plain-language description of a feature that RAISED the risk (positive SHAP). Wording only; no new facts.
    Repayment codes: -1 = paid on time and 1..9 = months late (UCI documentation); -2 = card not used and
    0 = only part of the bill paid (revolving credit) are the usual reading of two codes the documentation does not define."""
    s, pos = ("you", "your") if who == "you" else ("the customer", "their")
    month = MONTH_NAMES.get(int(feature[-1]), "") if feature[-1].isdigit() else ""
    if feature in PAY_STATUS:
        if value >= 1:
            return f"{s} paid {pos} {month} bill {_months(int(value))} late"
        if value == 0:
            return f"in {month}, {s} paid only part of {pos} bill"
        if value == -1:
            return f"{pos} payment in {month}"
        return f"{s} did not use {pos} card in {month}"
    if feature in BILL:
        if value == 0:
            return f"{s} owed nothing on {pos} card in {month}"
        if value < 0:
            return f"{s} had paid more than {s} owed in {month} (NT$ {-value:,.0f} in {pos} favour)"
        return f"{s} owed NT$ {value:,.0f} on {pos} card in {month}"
    if feature in PAYAMT:
        if value == 0:
            return f"{s} made no payment in {month}"
        return f"{s} paid only NT$ {value:,.0f} in {month}"
    if feature == "LIMIT_BAL":
        owner = "your" if who == "you" else "the customer's"
        return f"{owner} current card limit is low (NT$ {value:,.0f})"
    return feature


ROUTE_PLAIN = {
    "uncertain": "the risk is very close to the cut-off, so the system is unsure",
    "proxy": "the main reason can be linked to the customer's sex, and sex must not influence the decision",
    "auto": "the system makes a suggestion and the reviewer confirms it",
}


class ExplanationAgent:
    def __init__(self, prediction_agent):
        self.pa = prediction_agent
        self.explainer = shap.TreeExplainer(prediction_agent.model)

    def shap_values(self, X):
        return self.explainer.shap_values(X[FEATURES].astype(float))

    def top_factors(self, row, n=3):
        """Features that push this customer's risk UP the most (positive SHAP, log-odds scale)."""
        sv = self.shap_values(row.to_frame().T)[0]
        order = np.argsort(-sv)
        return [(FEATURES[i], float(row[FEATURES[i]]), float(sv[i])) for i in order[:n] if sv[i] > 0]

    def counterfactual(self, row):
        """Smallest change, among a fixed list of ACTIONABLE edits, that moves the case below the threshold.
        The credit limit is set by the lender and is not treated as actionable."""
        t = self.pa.threshold
        edits = []
        for k in range(1, 7):   # pay on time for the k most recent months
            e = {f"PAY_{i}": min(row[f"PAY_{i}"], 0) for i in range(1, k + 1)}
            edits.append(("you had paid on time last month" if k == 1 else f"you had paid on time over the last {k} months", e))
        for share in (0.25, 0.5):
            edits.append((f"you had owed {int(share*100)}% less on your card last month", {"BILL_AMT1": row["BILL_AMT1"] * (1 - share)}))
        for edit_text, change in edits:
            x = row.copy()
            for f, v in change.items():
                x[f] = v
            if all(x[f] == row[f] for f in change):
                continue
            p = float(self.pa.predict(x.to_frame().T)[0])
            if p < t:
                return {"change": edit_text, "new_probability": p}
        return None

    def text(self, row, factors, cf):
        """Plain-language explanation built ONLY from the SHAP factors and the counterfactual (faithful by construction)."""
        if not factors:
            return "No single reason stood out."
        msg = "The main reasons were: " + "; ".join(describe(f, v) for f, v, _ in factors) + "."
        if cf:
            msg += f" If {cf['change']}, your request would most likely have been approved."
        return msg

    @staticmethod
    def faithful(text, factors):
        """Check used when the text comes from a language model: every factor must be mentioned."""
        return all(describe(f, v).split("(")[0].strip().lower() in text.lower() for f, v, _ in factors)


def llm_paraphrase(template_text, model="claude-sonnet-5-5"):
    """OPTIONAL: rephrase the template text with a language model. Only runs if the `anthropic`
    package and an ANTHROPIC_API_KEY are available; otherwise the template text is returned.
    The prompt forbids adding reasons; the result must pass ExplanationAgent.faithful()."""
    try:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(model=model, max_tokens=200, messages=[{"role": "user", "content":
            "Rewrite this credit decision explanation for a customer in plain, polite English. "
            "Keep every reason and every number. Do not add any new reason or advice.\n\n" + template_text}])
        return resp.content[0].text
    except Exception:
        return template_text


# ------------------------------------------------------------------ 3. fairness audit
class FairnessAuditAgent:
    def __init__(self, max_gap=0.05):
        self.max_gap = max_gap

    def audit(self, test, p, threshold):
        y_true = test["default"].values
        y_pred = (p >= threshold).astype(int)          # 1 = predicted default -> decline suggested
        metrics = {"approval_rate": lambda yt, yp: 1 - selection_rate(yt, yp),
                   "wrongly_declined_rate": false_positive_rate,   # non-defaulters predicted to default
                   "missed_default_rate": false_negative_rate}
        report, flags = {}, []
        for attr in ["sex_label", "age_group", "education_label", "sex_x_age"]:
            groups = test[attr].where(test[attr].map(test[attr].value_counts()) >= 200, other=None)  # skip groups < 200 cases
            keep = groups.notna().values
            mf = MetricFrame(metrics=metrics, y_true=y_true[keep], y_pred=y_pred[keep], sensitive_features=groups[keep])
            gaps = (mf.by_group.max() - mf.by_group.min()).to_dict()
            report[attr] = {"by_group": mf.by_group.round(4).to_dict(), "gaps": gaps}
            flags += [f"{attr}: {m} gap {g:.3f}" for m, g in gaps.items() if g > self.max_gap]
        return report, flags

    def proxy_analysis(self, train, test):
        """Can the model's own inputs predict a protected attribute? AUC near 0.5 = weak proxy."""
        out = {}
        for attr, target in [("sex", (train["SEX"] == 2).astype(int)), ("age_46plus", (train["AGE"] > 45).astype(int))]:
            clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=SEED)
            y_test = (test["SEX"] == 2).astype(int) if attr == "sex" else (test["AGE"] > 45).astype(int)
            clf.fit(train[FEATURES], target)
            auc = roc_auc_score(y_test, clf.predict_proba(test[FEATURES])[:, 1])
            imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
            out[attr] = {"auc": float(auc), "top_features": imp.head(3).round(3).to_dict()}
        return out


# ------------------------------------------------------------------ 4. routing
class RoutingAgent:
    def __init__(self, threshold, band=0.05, proxy_features=()):
        self.t, self.band, self.proxy_features = threshold, band, set(proxy_features)

    def route(self, p, factors):
        decision = "decline" if p >= self.t else "approve"
        if abs(p - self.t) < self.band:
            return decision, "human review: uncertain score"
        if decision == "decline" and factors and factors[0][0] in self.proxy_features:
            return decision, "human review: decline driven mainly by a proxy-flagged feature"
        return decision, "automatic suggestion (reviewer confirms)"
