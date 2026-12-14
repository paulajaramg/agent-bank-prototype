# Agent Bank — explainable, human-in-the-loop credit-line review (MDSSBO-201)

Prototype for the course *AI in Business and Society* (Constructor University, MSc Data Science for Society and Business). Author: Paula Jaramillo, individual project, December 2026.

**Live prototype:** https://agent-bank-prototyp-x6z2p5s6wg5j5tdkcyqpku.streamlit.app/
Agent Bank is a fictional lender. Sign-in is simulated: any password works and nothing is stored.

## What it does

Four agents support credit-limit reviews for existing cardholders:

| Agent | Role |
| --- | --- |
| PredictionAgent | Logistic regression (benchmark) and XGBoost; cut-off chosen on validation data (Youden's J) |
| ExplanationAgent | Top-3 SHAP reasons in plain language and an actionable counterfactual |
| FairnessAuditAgent | Error rates by sex, age, education and sex × age (Fairlearn); proxy analysis |
| RoutingAgent | Sends uncertain scores (±5 points around the cut-off) and proxy-driven declines to a person |

The interface has a staff portal (the reviewer decides, overrides need a rationale, decisions are logged) and an online-banking view (the customer sees the outcome only after a person decides and can ask for a new review).

## Results on 6,000 test customers

AUC 0.71 (logistic regression) vs. 0.78 (XGBoost); 17.6% of cases routed to people; automatic suggestions correct 79.5%, routed cases 57.7%. Full results in `results/metrics.json` and in the project report.

## Run locally

```
pip install -r requirements.txt
python run_pipeline.py "path/to/default of credit card clients.xls"   # trains, evaluates, writes results/ and artifacts/
streamlit run app.py
```

Data: *Default of Credit Card Clients*, UCI Machine Learning Repository (Yeh & Lien, 2009). Download the .xls from UCI; it is not redistributed here. `hc_audit.py` runs the complementary audit on *Home Credit Default Risk* (Kaggle); those data must be downloaded from Kaggle under its rules and are not included.

## Files

- `agents.py` — the four agents
- `run_pipeline.py` — training, evaluation, fairness audit and figures (`results/`), trained objects (`artifacts/agents.joblib`)
- `app.py` — Streamlit interface; `art.py` — original SVG illustrations
- `hc_audit.py` — Home Credit fairness audit
- `app_v1_basic.py` — first, minimal interface (kept for reference)

## Design choices and limits

- Sex, age, marital status and education are **not** model inputs; they are used only by the fairness audit.
- Explanations are built only from SHAP factors and the counterfactual. Language-model rephrasing (`llm_paraphrase`) is optional, off by default, and must pass a faithfulness check.
- XGBoost training is not fully deterministic across machines; results can differ slightly from another run (versions are pinned in `requirements.txt`).
- Data from Taiwan (2005); the model would need retraining and a new audit before use in another market.

## Use of AI tools

Code and documentation were developed with the assistance of Claude (Anthropic); design decisions are the author's. See the project report for the full declaration.
