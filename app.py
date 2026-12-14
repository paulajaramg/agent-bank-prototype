"""
app.py — Agent Bank (fictional lender) · credit-line review prototype.   Run:  streamlit run app.py
Requires artifacts/agents.joblib (created by run_pipeline.py) and art.py (illustrations).
Only the interface lives here; all model logic stays in agents.py.
Sign-in is simulated: any password works and nothing is checked or stored.
"""
import csv, datetime, html, json, pathlib
import joblib, numpy as np, pandas as pd, streamlit as st
from agents import ExplanationAgent, RoutingAgent, describe, ROUTE_PLAIN, MONTH_NAMES
import art

st.set_page_config(page_title="Agent Bank", page_icon="🏦", layout="wide")
cap = lambda t: t[:1].upper() + t[1:]
esc = html.escape
NAVY, BLUE, ORANGE, BEIGE, GREEN, RED = "#14213d", "#2f6fa8", "#e08a3c", "#f4f1ea", "#2e7d5b", "#b23a3a"
LOG = pathlib.Path("decision_log.csv")
LOG_COLS = ["timestamp", "customer_id", "probability", "suggested", "final", "route", "rationale"]
DEMO_QUEUE = [23464, 3398, 20722, 28532, 27172]          # cases listed in the reviewer's queue


def md(s):
    """Render HTML through st.markdown without Markdown turning indented lines into code blocks."""
    st.markdown(" ".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


# ---------- data and agents ----------
@st.cache_resource
def load():
    S = joblib.load("artifacts/agents.joblib")
    pa = S["pa"]
    try:
        metrics = json.load(open("results/metrics.json"))
    except (OSError, ValueError):
        metrics = None
    return S, pa, ExplanationAgent(pa), RoutingAgent(pa.threshold, proxy_features=S["proxy_features"]), metrics


S, pa, ea, ra, metrics = load()
test, p_test = S["test"], S["p_test"]
ids = test["ID"].astype(int).tolist()


@st.cache_data
def assess(case_id):
    i = int(np.where(test["ID"].values == case_id)[0][0])
    row, p = test.iloc[i], float(p_test[i])
    factors = ea.top_factors(row)
    decision, route = ra.route(p, factors if p >= pa.threshold else [])
    cf = ea.counterfactual(row) if decision == "decline" else None
    key = "uncertain" if "uncertain" in route else ("proxy" if "proxy" in route else "auto")
    return i, p, [(f, float(v), float(s)) for f, v, s in factors], decision, key, cf


def last_action(case_id):
    """Latest logged entry for a case: 'approve' / 'decline' (reviewer) or 'pending' (customer asked for review)."""
    if not LOG.exists():
        return None
    log = pd.read_csv(LOG)
    log = log[log["customer_id"] == case_id]
    return None if log.empty else str(log.iloc[-1]["final"])


def write_log(values):
    new = not LOG.exists()
    with LOG.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(LOG_COLS)
        w.writerow(values)


def status_text(v):
    v = int(v)
    if v == -2: return "Card not used"
    if v == -1: return "Paid in full"
    if v == 0: return "Paid part of the bill"
    return f"<span class='late'>{v} month{'s' if v > 1 else ''} late</span>"


def history_table(row):
    rows = "".join(f"<tr><td>{MONTH_NAMES[k][:3]} 2005</td><td>NT$ {row[f'BILL_AMT{k}']:,.0f}</td>"
                   f"<td>NT$ {row[f'PAY_AMT{k}']:,.0f}</td><td>{status_text(row[f'PAY_{k}'])}</td></tr>" for k in range(1, 7))
    return f"<table class='ab-t'><tr><th>Month</th><th>Bill</th><th>Paid</th><th>Status</th></tr>{rows}</table>"


# ---------- styling ----------
md(f"""<style>
.block-container {{padding-top: 1.1rem; max-width: 1280px;}}
[data-testid="stHeader"] {{background: transparent;}}
.ab-top {{display:flex; align-items:center; justify-content:space-between; background:{NAVY}; color:white; padding:12px 22px; border-radius:12px; margin-bottom:16px;}}
.ab-brand {{display:flex; align-items:center; gap:12px; font-size:21px; font-weight:700; letter-spacing:.3px;}}
.ab-logo {{width:38px; height:38px; border-radius:9px; background:{ORANGE}; display:flex; align-items:center; justify-content:center; font-weight:800; color:{NAVY}; font-size:16px; flex:none;}}
.ab-sub {{font-size:12px; opacity:.75; font-weight:400;}}
.ab-nav {{display:flex; gap:22px; font-size:14px;}}
.ab-nav span {{opacity:.75; padding-bottom:4px;}}
.ab-nav span.on {{opacity:1; border-bottom:2px solid {ORANGE}; font-weight:600;}}
.ab-user {{display:flex; align-items:center; gap:10px; font-size:13px;}}
.ab-avatar {{width:34px; height:34px; border-radius:50%; background:{BLUE}; display:flex; align-items:center; justify-content:center; font-weight:700;}}
.ab-pill {{background:rgba(255,255,255,.14); padding:4px 10px; border-radius:20px; font-size:11px;}}
.ab-card {{background:white; border:1px solid #e3e0d8; border-radius:12px; padding:16px 20px; margin-bottom:14px;}}
.ab-label {{font-size:12px; text-transform:uppercase; letter-spacing:.8px; color:#6a7385; margin-bottom:6px;}}
.ab-value {{font-size:26px; font-weight:700; color:{NAVY};}}
.ab-small {{font-size:13px; color:#6a7385;}}
.ab-chip {{display:inline-block; padding:4px 12px; border-radius:20px; font-weight:700; font-size:15px;}}
.ab-alert {{border-left:5px solid {ORANGE}; background:#fdf3e8; padding:12px 16px; border-radius:8px; color:{NAVY}; margin-bottom:14px;}}
.ab-ok {{border-left:5px solid {BLUE}; background:#eef4fa; padding:12px 16px; border-radius:8px; color:{NAVY}; margin-bottom:14px;}}
.ab-reason {{display:flex; align-items:center; gap:14px; margin:10px 0;}}
.ab-reason-t {{flex:3; color:{NAVY};}}
.ab-reason-b {{flex:2; background:#ece9e1; border-radius:6px; height:10px;}}
.ab-reason-b > div {{background:{BLUE}; height:10px; border-radius:6px;}}
.ab-msg {{background:white; border:1px solid #e3e0d8; border-radius:14px; overflow:hidden; box-shadow:0 6px 24px rgba(20,33,61,.07); margin-bottom:12px;}}
.ab-msg-h {{background:{NAVY}; color:white; padding:12px 20px; display:flex; align-items:center; justify-content:space-between; font-weight:600; font-size:15px;}}
.ab-msg-b {{padding:18px 22px; color:{NAVY}; line-height:1.55;}}
.ab-msg-b ul {{margin:6px 0 12px 0;}}
.ab-todo {{background:{BEIGE}; border-radius:10px; padding:12px 16px; margin:12px 0;}}
.ab-foot {{font-size:12px; color:#6a7385; margin-top:10px;}}
.ab-tiles {{display:grid; grid-template-columns:repeat(6,1fr); gap:12px; margin-bottom:16px;}}
.ab-tile {{background:white; border:1px solid #e3e0d8; border-radius:12px; padding:14px 8px; text-align:center; font-size:13px; color:{NAVY}; font-weight:600;}}
.ab-tile img {{display:block; margin:0 auto 6px auto;}}
.ab-steps {{display:flex; flex-direction:column; gap:0;}}
.ab-step {{display:flex; gap:12px; align-items:flex-start; padding-bottom:14px; position:relative;}}
.ab-dot {{width:22px; height:22px; border-radius:50%; flex:none; display:flex; align-items:center; justify-content:center; color:white; font-size:13px; font-weight:700;}}
.ab-step-t {{color:{NAVY}; font-weight:600; font-size:14px;}}
.ab-step-s {{color:#6a7385; font-size:12.5px;}}
table.ab-t {{width:100%; border-collapse:collapse; font-size:14px;}}
table.ab-t th {{text-align:left; color:#6a7385; font-weight:600; border-bottom:1px solid #e3e0d8; padding:6px 8px;}}
table.ab-t td {{padding:6px 8px; border-bottom:1px solid #f0ede6; color:{NAVY};}}
.late {{color:{RED}; font-weight:600;}}
@media (max-width: 820px) {{
  .ab-nav {{display:none;}}
  .ab-user > div:first-child, .ab-pill {{display:none;}}
  .ab-top {{padding:10px 14px;}}
  .ab-brand {{font-size:18px;}}
  .ab-tiles {{grid-template-columns:repeat(3,1fr);}}
  .ab-value {{font-size:22px;}}
  table.ab-t {{font-size:12.5px;}}
  table.ab-t th, table.ab-t td {{padding:5px 4px;}}
}}
.ab-login {{background:white; border:1px solid #e3e0d8; border-radius:16px; padding:8px 26px 18px 26px; box-shadow:0 6px 24px rgba(20,33,61,.07);}}
</style>""")

ss = st.session_state
ss.setdefault("role", None)
if ss.role is None and st.query_params.get("as") in ("staff", "customer"):      # keep the sign-in across page reloads
    ss.role = st.query_params["as"]
    if ss.role == "customer":
        ss.customer = int(st.query_params.get("cust", 3398))


def topbar(nav=None, active=None, user=None, sub=""):
    nav_html = "".join(f"<span class='{'on' if n == active else ''}'>{n}</span>" for n in (nav or []))
    user_html = (f"<div class='ab-user'><div style='text-align:right'>{user[0]}<div class='ab-sub'>{user[1]}</div></div>"
                 f"<div class='ab-avatar'>{user[2]}</div></div>") if user else "<div class='ab-pill'>Fictional lender · academic prototype</div>"
    md(f"""<div class="ab-top"><div class="ab-brand"><div class="ab-logo">AB</div><div>Agent Bank<div class="ab-sub">{sub}</div></div></div>
    <div class="ab-nav">{nav_html}</div>{user_html}</div>""")


# =====================================================================
# 1. SIMULATED SIGN-IN
# =====================================================================
if ss.role is None:
    md("<style>section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl']{display:none;}</style>")
    topbar(sub="Personal banking · Cards · Credit")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        md(f"<img src='{art.hero_login()}' style='width:100%;border-radius:22px'>")
    with right:
        md("<div style='height:8px'></div>")
        t_cus, t_staff = st.tabs(["Online banking", "Staff portal"])
        with t_cus:
            md(f"<h3 style='color:{NAVY};margin:6px 0 0 0'>Welcome back</h3><div class='ab-small'>Sign in to see your cards and messages.</div>")
            cid = st.selectbox("Customer number", ids, index=ids.index(3398), key="login_cid")
            st.text_input("Password", type="password", key="login_pw_c", placeholder="Any password (demo)")
            if st.button("Sign in", type="primary", use_container_width=True, key="go_c"):
                ss.role, ss.customer = "customer", int(cid)
                st.query_params.update({"as": "customer", "cust": str(int(cid))})
                st.rerun()
            md("<div class='ab-small' style='display:flex;justify-content:space-between;margin-top:6px'>"
               "<span>Forgot your password?</span><span>Open an account</span></div>")
        with t_staff:
            md(f"<h3 style='color:{NAVY};margin:6px 0 0 0'>Staff portal</h3><div class='ab-small'>Credit-line review · internal use only.</div>")
            st.text_input("Employee ID", value="AB-04217", key="login_emp")
            st.text_input("Password", type="password", key="login_pw_s", placeholder="Any password (demo)")
            if st.button("Sign in", type="primary", use_container_width=True, key="go_s"):
                ss.role = "staff"
                st.query_params["as"] = "staff"
                st.rerun()
            md("<div class='ab-small' style='margin-top:6px'>Access is logged for audit purposes.</div>")
        md("<div class='ab-foot'>🔒 Simulated sign-in for an academic prototype: no password is checked or stored. "
           "Agent Bank is a fictional lender. Data: UCI Default of Credit Card Clients (Taiwan, 2005).</div>")
    st.stop()


def sign_out():
    for k in ["role", "customer"]:
        ss.pop(k, None)
    st.query_params.clear()
    st.rerun()


# =====================================================================
# 2. STAFF PORTAL — reviewer workspace (human in the loop)
# =====================================================================
if ss.role == "staff":
    topbar(["Dashboard", "Review queue", "Customers", "Reports", "Audit log"], "Review queue",
           ("Credit analyst", "AB-04217 · Retail cards", "CA"), "Staff portal · credit-line review")

    st.sidebar.markdown(f"<h3 style='color:{NAVY};margin-bottom:0'>Review queue</h3>"
                        "<span style='color:#6a7385;font-size:13px'>Credit-limit increase requests</span>", unsafe_allow_html=True)
    start = int(st.query_params.get("case", DEMO_QUEUE[0]))
    for cid in DEMO_QUEUE:
        _, p_, _, d_, k_, _ = assess(cid)
        done = last_action(cid)
        tag = {"approve": "✅ approved", "decline": "✅ declined", "pending": "🔁 re-review"}.get(
            done, "🟠 review" if k_ != "auto" else "⚪ confirm")
        if st.sidebar.button(f"CR-{cid}  ·  {p_:.0%}  ·  {tag}", key=f"q{cid}", use_container_width=True,
                             type="primary" if cid == start else "secondary"):
            st.query_params["case"] = str(cid)
            st.rerun()
    case_id = st.sidebar.selectbox("Open any case from the test set", ids, index=ids.index(start) if start in ids else 0)
    if case_id != start:
        st.query_params["case"] = str(case_id)
        st.rerun()
    if LOG.exists() and st.sidebar.button("Start a new demo (archive decision log)", use_container_width=True):
        LOG.rename(f"decision_log_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv")
        st.rerun()
    if st.sidebar.button("Sign out", use_container_width=True):
        sign_out()

    # portfolio indicators (from the evaluation on 6,000 test customers)
    open_cases = sum(last_action(c) in (None, "pending") for c in DEMO_QUEUE)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"<div class='ab-card'><div class='ab-label'>Open cases in my queue</div><div class='ab-value'>{open_cases} / {len(DEMO_QUEUE)}</div></div>", unsafe_allow_html=True)
    if metrics:
        k2.markdown(f"<div class='ab-card'><div class='ab-label'>Cases sent to people (test set)</div><div class='ab-value'>{metrics['routing']['share_to_human']:.0%}</div></div>", unsafe_allow_html=True)
        k3.markdown(f"<div class='ab-card'><div class='ab-label'>Model ranking quality (AUC)</div><div class='ab-value'>{metrics['performance']['model']['auc']:.2f}</div></div>", unsafe_allow_html=True)
        k4.markdown(f"<div class='ab-card'><div class='ab-label'>Fairness flags, last audit</div><div class='ab-value'>{len(metrics['flags'])}</div></div>", unsafe_allow_html=True)

    i, p, factors, decision, key, cf = assess(case_id)
    row = test.iloc[i]
    md(f"<div class='ab-label' style='margin-top:4px'>Case CR-{case_id} · existing cardholder · request: credit-limit increase</div>")
    c1, c2, c3, c4 = st.columns(4)
    sug_col = RED if decision == "decline" else GREEN
    c1.markdown(f"<div class='ab-card'><div class='ab-label'>Risk of not paying next month</div><div class='ab-value'>{p:.0%}</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='ab-card'><div class='ab-label'>System suggestion</div><div class='ab-value'><span class='ab-chip' style='background:{sug_col}1a;color:{sug_col}'>{decision.upper()}</span></div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='ab-card'><div class='ab-label'>Bank rule: decline if risk above</div><div class='ab-value'>{pa.threshold:.0%}</div></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='ab-card'><div class='ab-label'>Current card limit</div><div class='ab-value'>NT$ {row['LIMIT_BAL']:,.0f}</div></div>", unsafe_allow_html=True)

    t = pa.threshold
    lo, hi = max(0.0, t - ra.band), min(1.0, t + ra.band)
    md(f"""<div class='ab-card'><div class='ab-label'>Where this case sits</div>
    <div style='position:relative;height:34px;margin-top:8px'>
    <div style='position:absolute;top:12px;left:0;right:0;height:10px;border-radius:6px;background:linear-gradient(90deg,#d7e6f3,#f6dcc4)'></div>
    <div style='position:absolute;top:7px;height:20px;left:{lo*100:.1f}%;width:{(hi-lo)*100:.1f}%;background:rgba(224,138,60,.40);border-radius:4px'></div>
    <div style='position:absolute;top:1px;height:32px;left:{t*100:.1f}%;border-left:2px dashed {NAVY}'></div>
    <div style='position:absolute;top:6px;left:calc({p*100:.1f}% - 11px);width:22px;height:22px;border-radius:50%;background:{NAVY};border:3px solid white;box-shadow:0 0 0 1px {NAVY}'></div>
    </div>
    <div style='display:flex;justify-content:space-between;font-size:12px;color:#6a7385;margin-top:4px'><span>0% · low risk</span>
    <span>dot = this case ({p:.0%}) · dashed line = cut-off ({t:.0%}) · shaded = too close to call ({lo:.0%}–{hi:.0%})</span>
    <span>100% · high risk</span></div></div>""")

    if last_action(case_id) == "pending":
        md("<div class='ab-alert'><b>🔁 The customer asked for a person to review this decision.</b> "
           "Please look at the case again and log a new decision.</div>")
    if key == "auto":
        md(f"<div class='ab-ok'><b>Automatic suggestion.</b> {cap(ROUTE_PLAIN['auto'])}.</div>")
    else:
        md(f"<div class='ab-alert'><b>⚠ Sent to a human reviewer:</b> {ROUTE_PLAIN[key]}.</div>")

    left, right = st.columns([1.15, 1])
    with left:
        top = max([s for _, _, s in factors], default=1) or 1
        rows = "".join(f"<div class='ab-reason'><div class='ab-reason-t'>{esc(cap(describe(f, v, who='customer')))}</div>"
                       f"<div class='ab-reason-b'><div style='width:{min(100, 100 * s / top):.0f}%'></div></div></div>"
                       for f, v, s in factors)
        cf_txt = (f"<div class='ab-todo'><b>What would change the suggestion:</b> approval if {esc(cf['change'])} "
                  f"(risk would fall to {cf['new_probability']:.0%}).</div>") if cf else ""
        md(f"<div class='ab-card'><div class='ab-label'>Main reasons for the risk · longer bar = bigger influence</div>"
           f"{rows or 'No factor raised the risk noticeably.'}{cf_txt}</div>")
    with right:
        md(f"<div class='ab-card'><div class='ab-label'>Account history · last 6 months</div>{history_table(row)}"
           f"<div class='ab-foot'>Sex, age, marital status and education are not shown and are not used by the model; "
           f"they are used only in the separate fairness audit.</div></div>")

    md("<div class='ab-label' style='margin-top:6px'>Reviewer decision</div>")
    d1, d2 = st.columns([1, 2])
    final = d1.radio("Final decision", ["approve", "decline"], index=0 if decision == "approve" else 1, horizontal=True,
                     key=f"final_{case_id}")   # one widget per case, so a choice never carries over to the next case
    rationale = d2.text_area("Rationale (required if you override the suggestion)", height=90, key=f"rationale_{case_id}")
    if st.button("Log decision", type="primary"):
        if final != decision and not rationale.strip():
            st.error("Please give a rationale for overriding the suggestion.")
        else:
            write_log([datetime.datetime.now().isoformat(timespec="seconds"), case_id, round(p, 4),
                       decision, final, key, rationale])
            ss["flash"] = True
            st.rerun()
    if ss.pop("flash", None):
        st.success("Decision logged in the audit trail. The customer's notification now shows the final decision.")
    if LOG.exists():
        log = pd.read_csv(LOG)
        log = log[log["customer_id"] == case_id]
        if len(log):
            with st.expander(f"Audit trail for CR-{case_id} ({len(log)} entr{'y' if len(log) == 1 else 'ies'})"):
                st.dataframe(log.drop(columns=["customer_id"]), hide_index=True)
    st.stop()


# =====================================================================
# 3. ONLINE BANKING — what the customer sees
# =====================================================================
md("<style>section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl']{display:none;}</style>")
case_id = ss.customer
i, p, factors, decision, key, cf = assess(case_id)
row = test.iloc[i]
final_now = last_action(case_id)
unread = 1 if final_now in ("approve", "decline") else 0
topbar(["Home", "Cards", "Payments", "Transfers", f"Messages ({unread})" if unread else "Messages", "Help"], "Home",
       (f"Customer {case_id}", "Personal banking", "C"), "Online banking")
_, so = st.columns([6, 1])
if so.button("Sign out", use_container_width=True):
    sign_out()

md(f"<img src='{art.banner()}' style='width:100%;border-radius:18px;margin-bottom:16px'>")

limit, owed = float(row["LIMIT_BAL"]), float(row["BILL_AMT1"])
cA, cB = st.columns([1, 1.6], gap="large")
with cA:
    md(f"<img src='{art.card(f'{case_id % 10000:04d}')}' style='width:100%;max-width:380px'>"
       f"<div class='ab-small' style='margin-top:6px'>Agent Classic credit card</div>")
with cB:
    b1, b2, b3 = st.columns(3)
    b1.markdown(f"<div class='ab-card'><div class='ab-label'>Credit limit</div><div class='ab-value'>NT$ {limit:,.0f}</div></div>", unsafe_allow_html=True)
    b2.markdown(f"<div class='ab-card'><div class='ab-label'>September bill</div><div class='ab-value'>NT$ {owed:,.0f}</div></div>", unsafe_allow_html=True)
    b3.markdown(f"<div class='ab-card'><div class='ab-label'>Available credit</div><div class='ab-value'>NT$ {max(0.0, limit - owed):,.0f}</div></div>", unsafe_allow_html=True)
    tiles = [("pay", "Pay my bill"), ("limit", "Increase my limit"), ("doc", "Statements"),
             ("lock", "Freeze card"), ("mail", "Messages"), ("help", "Help")]
    md("<div class='ab-tiles'>" + "".join(f"<div class='ab-tile'><img src='{art.icon(k)}'>{t}</div>" for k, t in tiles) + "</div>")

# message (only after a person has decided) and request tracker
if final_now is None:
    body = ("<p>Thank you for your request for a higher credit limit. "
            "<b>A member of our team is reviewing it</b>, and we will let you know the decision soon.</p>")
elif final_now == "pending":
    body = ("<p>We received your request to have a person look at your case again. "
            "<b>A member of our team is reviewing it</b> and will contact you.</p>")
elif final_now == "approve":
    body = ("<p>Good news: after reviewing your account, <b>we have approved your request</b> for a higher "
            "credit limit. Your new limit will appear in your account soon.</p>")
else:
    reasons = "".join(f"<li>{esc(cap(describe(f, v)))}.</li>" for f, v, _ in factors)
    todo = (f"<div class='ab-todo'><b>What you can do</b><br>If {esc(cf['change'])}, your request would most likely "
            f"have been approved.</div>") if cf else ""
    body = (f"<p>Thank you for your request for a higher credit limit. After reviewing your account, "
            f"<b>we cannot approve it at this time</b>.</p><p>The main reasons were:</p><ul>{reasons}</ul>{todo}"
            f"<p>You have the right to ask a person at Agent Bank to review this decision.</p>")

m1, m2 = st.columns([1.6, 1], gap="large")
with m1:
    md(f"""<div class='ab-msg'><div class='ab-msg-h'><span>✉ Your credit-limit request</span><span class='ab-pill'>Ref. CR-{case_id}</span></div>
    <div class='ab-msg-b'><p>Hello,</p>{body}
    <div class='ab-foot'>NT$ = New Taiwan dollars. This message was prepared with the help of an automated system and checked by
    our team. Agent Bank is a fictional lender used for an academic prototype.</div></div></div>""")
    if final_now == "decline":
        if st.button("Ask a person to review my case", type="primary"):
            write_log([datetime.datetime.now().isoformat(timespec="seconds"), case_id, round(p, 4), decision,
                       "pending", "customer requested human review", ""])
            st.rerun()
with m2:
    decided = final_now in ("approve", "decline")
    steps = [("Request received", "Credit-limit increase", "done"),
             ("Automated assessment", "Risk estimate and reasons prepared", "done"),
             ("Reviewed by a person", "A credit analyst checks every request",
              "done" if decided else "now"),
             ("Decision sent to you", {"approve": "Approved", "decline": "Not approved this time"}.get(final_now, "Waiting"),
              "done" if decided else "todo")]
    if final_now == "pending":
        steps.append(("Second review by a person", "You asked us to look again", "now"))
    col = {"done": GREEN, "now": ORANGE, "todo": "#c9ccd3"}
    sym = {"done": "✓", "now": "•", "todo": ""}
    md("<div class='ab-card'><div class='ab-label'>Request status</div><div class='ab-steps'>" +
       "".join(f"<div class='ab-step'><div class='ab-dot' style='background:{col[s]}'>{sym[s]}</div>"
               f"<div><div class='ab-step-t'>{t}</div><div class='ab-step-s'>{d}</div></div></div>" for t, d, s in steps) +
       "</div></div>")

md(f"<div class='ab-card'><div class='ab-label'>Recent statements</div>{history_table(row)}</div>")
