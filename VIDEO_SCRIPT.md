# Video script

1. **Goal (20 seconds):** “This project predicts Titanic survival using a multi-agent data-science workflow.”
2. **Architecture (45 seconds):** Show the loader, profiler, modeler, and validator agents. Each agent produces a typed artifact consumed by the next agent.
3. **Leakage controls (60 seconds):** Explain that the hold-out set is split first with stratification. Feature preprocessing is inside a scikit-learn Pipeline and ColumnTransformer, so imputers and encoders learn only from development data. The hold-out is not used during model selection.
4. **Baseline (30 seconds):** Show the majority-class DummyClassifier and explain why a baseline is required before claiming improvement.
5. **Metrics (45 seconds):** Show accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, and PR-AUC. Emphasize that accuracy alone can hide class imbalance.
6. **Results (45 seconds):** Open `outputs/run_summary.md` and `outputs/metrics.json`. Compare the baseline and logistic regression on the untouched hold-out.
7. **Reflection (30 seconds):** State the data source, limitations, and that the fallback is synthetic only when the public dataset is unavailable.
