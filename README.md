# FraudLens | Bank Account Fraud Detection

[Open the bilingual Streamlit demo](https://fraudlens-risk.streamlit.app/) · [Explore the analysis](notebooks/Bank_Account_Fraud_Analysis.ipynb) · [View evaluation metrics](reports/metrics/validation_vs_test.csv)

**If a review team can examine 15% of applications, how many fraud cases can it find?**

On the final month of the synthetic Bank Account Fraud dataset, the highest-ranked 14,526 applications contained **1,093 of 1,428 fraud cases**. That leaves 335 missed cases and 13,433 legitimate applications in the queue. A flag requests human review. It does not establish fraud.

## Evaluation

| Metric | Validation · month 6 | Test · month 7 |
|---|---:|---:|
| Applications | 108,168 | 96,843 |
| Fraud prevalence | 1.34% | 1.47% |
| ROC-AUC | 0.8948 | 0.8991 |
| Average precision | 0.1850 | 0.2240 |
| Recall at 15% capacity | 77.03% | 76.54% |
| Precision at 15% capacity | 6.88% | 7.52% |

The test queue concentrated fraud at **5.10 times** the population rate. Results describe a historical simulation. Live performance depends on changes in the applicant population and review capacity.

![Cumulative gains and lift](reports/figures/gains_lift_curves.png)

## How ranking works

The analysis covers one million applications. The final workflow uses months 0–5 for training and month 6 for validation. The notebook compares baseline classifiers, class weighting and resampling, then explores boosted trees and hyperparameter tuning.

Each optimized model (CatBoost, XGBoost and LightGBM) produces a score. FraudLens ranks each score against that model's fixed validation distribution and averages the three ranks equally. The output is a relative risk score, not a calibrated probability. Batch review takes the highest 15% with stable tie handling. Individual review uses a validation-derived cutoff.

[SHAP comparisons](reports/shap/comparative_shap_heatmap.png) describe feature contributions to model outputs. They do not establish causality.

## Run the app

From the repository root in a fresh Python environment, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select **EN**, open batch analysis and upload [100 sample applications](data/samples/demo_batch_100.csv). The review queue should include 15 rows. Use synthetic inputs only. Load serialized models only from trusted sources.

Run the regression and interface tests with `python -m unittest discover -s tests`.

## Revisit the analysis

The notebook preserves the original analysis through the final evaluation. Local deployment and package installation cells were omitted. Place the Bank Account Fraud dataset's Base.csv beside the notebook and launch Jupyter from that folder. Training additionally uses imbalanced-learn and Optuna. GPU-specific CatBoost cells require compatible hardware or CPU settings. The app runs from saved artifacts without the full training dataset.

## Project team

Damla Eraslan and Burak Gökçe · Workintech Data Science final project  
Streamlit application developed by Damla Eraslan.
