# Data Science Exercise - Credit card default: Azure ML pipeline

Binary classifier for `default payment next month` (UCI, 30k clients, 22% defaults), built as an Azure ML SDK v2
pipeline on a cluster that scales to zero (`cpu-cluster`, Standard_DS3_v2). Each step runs one script from `src/`.
`scripts/run_local.py` runs the same scripts locally.

## Pipeline

1. **Preprocess.** No missing values. Drop duplicates, then a stratified 80/20 split (seed 42):
   - **v1:** the 23 raw columns.
   - **v2:** 58 features.
     - Undocumented category codes merged.
     - Repayment status split into months late, no consumption and revolving.
     - Share of each bill paid the next month, unpaid amounts, utilisation, counts of late months.
   - **v3:** v2 plus 6-month statistics, trends and streaks (98 features), then reduced with `--drop_no_gain`
     (each feature is shuffled on the validation folds and dropped if the score doesn't fall: 98 → 59).
2. **Train.** Optuna (50 trials) on mean ROC-AUC over 5-fold CV. The threshold is set on out-of-fold predictions to
   catch 80% of defaulters.
3. **Metrics.**
   - ROC-AUC: ranking and the tuning target.
   - PR-AUC: focuses on defaulters.
   - Brier score: probability calibration.
   - Recall and precision: at the threshold.
4. **Register and evaluate.**
   - a. Register the model in the workspace as `credit-default`.
   - b. Load the registered model and score the test set once.

Screenshots of the pipeline run and the registered model: `docs/screenshots/`.

## Results (test set, 5,993 clients)

| Run | Features | ROC-AUC | PR-AUC | Brier | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| v1 LightGBM | 23 | 0.776 | 0.551 | 0.135 | 0.78 | 0.34 |
| v2 LightGBM | 58 | 0.781 | 0.569 | 0.134 | 0.79 | 0.34 |
| v2 LightGBM, tuned on PR-AUC | 58 | 0.775 | 0.562 | 0.181 | 0.78 | 0.35 |
| v2 LightGBM, no SEX / MARRIAGE / AGE | 55 | 0.779 | 0.561 | 0.135 | 0.77 | 0.36 |
| v2 logistic regression | 58 | 0.767 | 0.512 | 0.188 | 0.80 | 0.34 |
| v3 LightGBM (drop_no_gain) | 59 | 0.781 | 0.565 | 0.134 | 0.80 | 0.35 |

Full table: `outputs/runs/comparison.csv`.

## Notes

- Best models: LightGBM v3 (drop_no_gain) and v2 and have the best-calibrated probabilities (ROC-AUC 0.781, Brier 0.134; always predicting 22% gives 0.172). Calibration matters because the score is used as a
probability of default, not only to rank clients.
- Dropping SEX, MARRIAGE and AGE costs about 0.002 ROC-AUC (`notebooks/output_fairness_check_1.ipynb`).
- Business goal: catch most defaulters at minimum cost. The threshold (0.145, set on out-of-fold predictions) catches 80% of them, but
  flags about half of all clients, and about 1 in 3 flagged clients defaults. It's the lowest-cost threshold if
  a missed default costs 5× a false alarm, an assumed ratio set by `--cost_fn` / `--cost_fp` (`train_report/06_threshold_tradeoff.png`).

## How to run

```bash
pip install -r requirements.txt        # local
python scripts/run_local.py --versions v2 --n_trials 50

az login                                                              # Azure ML (config.json in the root)
python scripts/register_data.py
python pipeline/run_pipeline.py --versions v3 --drop_no_gain
```

Data: Yeh, I-Cheng (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository,
https://doi.org/10.24432/C55S3H (CC BY 4.0).


Francisco Salgado
