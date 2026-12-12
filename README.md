# Explainable, human-in-the-loop credit risk assistant (MDSSBO-201)

Credit-line reviews for existing credit card customers, using the UCI "Default of Credit Card Clients" data (Yeh & Lien, 2009).

## Run
    pip install -r requirements.txt
    python run_pipeline.py "default of credit card clients.xls"   # trains, evaluates, saves results/ and artifacts/
    streamlit run app.py                                           # reviewer and customer views

## Files
- agents.py — the four agents (prediction, explanation, fairness audit, routing)
- run_pipeline.py — evaluation and figures (results/)
- app.py — front end; logs reviewer decisions to decision_log.csv

## Design choices
- Sex, age, marital status and education are NOT model inputs; they are used only by the fairness audit.
- The decision threshold is chosen on the validation set (Youden's J), never on the test set.
- Customer explanations are built only from the SHAP factors and the counterfactual. A language-model rephrasing
  (llm_paraphrase) is optional and must pass the faithfulness check.
