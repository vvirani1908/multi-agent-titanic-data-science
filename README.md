# Multi-Agent Titanic Data Science System

This project satisfies the assignment by running a complete, leakage-safe classification workflow through specialized data-science agents.

## What it does

- Loads Titanic data from Seaborn when available, with a deterministic local fallback.
- Uses specialized agents for loading, profiling, feature engineering, modeling, and validation.
- Keeps preprocessing inside scikit-learn pipelines.
- Uses a stratified development/hold-out split.
- Compares a majority-class baseline with a logistic-regression model.
- Reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, and PR-AUC.
- Never uses the final hold-out set to select features, tune models, or make decisions.

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 run_pipeline.py
```

Artifacts are written to `outputs/`:

- `metrics.json` — model and baseline metrics
- `holdout_predictions.csv` — untouched hold-out predictions
- `profile.json` — data-quality profile
- `run_summary.md` — human-readable report

## Suggested video walkthrough

Use `VIDEO_SCRIPT.md` as a 3–5 minute explanation script. The key demonstration is that the hold-out set is split before model development and is evaluated exactly once at the end.

## Project structure

```text
skills/                 Reusable SKILL.md instructions
src/multi_agent_ds.py   Agent implementations and orchestration
run_pipeline.py         End-to-end entry point
tests/                  Smoke tests
```

## Honest limitations

The fallback data is synthetic and is only used when the public Titanic dataset cannot be downloaded. The generated report identifies which source was used. For a graded run with internet access, the Seaborn Titanic dataset is preferred.
