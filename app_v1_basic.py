"""
app.py — reviewer and customer front end.   Run:  streamlit run app.py
Requires artifacts/agents.joblib, created by run_pipeline.py.
"""
import csv, datetime, pathlib
import joblib, numpy as np, pandas as pd, streamlit as st
from agents import ExplanationAgent, RoutingAgent, describe, FEATURES, ROUTE_PLAIN

st.set_page_config(page_title="Credit-line review assistant", layout="wide")
cap = lambda t: t[:1].upper() + t[1:]
S = joblib.load("artifacts/agents.joblib")
pa, test, p_test = S["pa"], S["test"], S["p_test"]
ea = ExplanationAgent(pa)
ra = RoutingAgent(pa.threshold, proxy_features=S["proxy_features"])

st.sidebar.header("Case selection")
ids = test["ID"].astype(int).tolist()
start = int(st.query_params.get("case", ids[0]))          # e.g. ?case=23464 opens a given case
case_id = st.sidebar.selectbox("Customer ID (test set)", ids, index=ids.index(start) if start in ids else 0)
i = int(np.where(test["ID"].values == case_id)[0][0])
row, p = test.iloc[i], float(p_test[i])
factors = ea.top_factors(row)
decision, route = ra.route(p, factors if p >= pa.threshold else [])
cf = ea.counterfactual(row) if decision == "decline" else None

st.title("Credit-line review assistant")
st.caption("Request: credit-limit increase for an existing cardholder. Protected attributes are not model inputs.")
tab_rev, tab_cus = st.tabs(["Reviewer view", "Customer view"])

with tab_rev:
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk of not paying next month", f"{p:.0%}")
    c2.metric("System suggestion", decision.upper())
    c3.metric("Rule", f"Decline if risk > {pa.threshold:.0%}")
    key = "uncertain" if "uncertain" in route else ("proxy" if "proxy" in route else "auto")
    st.info(("Sent to a human reviewer: " if key != "auto" else "") + ROUTE_PLAIN[key])
    st.subheader("Main reasons for the risk (longer bar = bigger influence)")
    if factors:
        top = max(v for _, _, v in factors)
        for f, v, sv in factors:
            c_text, c_bar = st.columns([3, 2])
            c_text.write(cap(describe(f, v, who="customer")))
            c_bar.progress(min(1.0, sv / top))
    else:
        st.write("No factor raised the risk noticeably.")
    if cf:
        st.write(f"**What would have changed the suggestion:** approval if {cf['change']} (risk would fall to {cf['new_probability']:.0%}).")
    st.subheader("Reviewer decision")
    final = st.radio("Final decision", ["approve", "decline"], index=0 if decision == "approve" else 1, horizontal=True)
    rationale = st.text_area("Rationale (required if you override the suggestion)")
    if st.button("Log decision"):
        if final != decision and not rationale.strip():
            st.error("Please give a rationale for overriding the suggestion.")
        else:
            log = pathlib.Path("decision_log.csv"); new = not log.exists()
            with log.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new: w.writerow(["timestamp", "customer_id", "probability", "suggested", "final", "route", "rationale"])
                w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), case_id, round(p, 4), decision, final, route, rationale])
            st.success("Decision logged.")

with tab_cus:
    st.subheader("Your credit-limit request")
    if decision == "approve":
        st.write("Your request is likely to be approved. A reviewer will confirm the decision.")
    else:
        st.write("Your request could not be approved at this time.")
        st.write("The main reasons were:")
        st.markdown("\n".join(f"- {cap(describe(f, v))}." for f, v, _ in factors))
        if cf:
            st.write(f"**If {cf['change']}, your request would most likely have been approved.**")
        st.caption("NT$ = New Taiwan dollars.")
        st.caption("You can ask for a person to review this decision.")
