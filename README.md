# Card Transaction Fraud Analysis

Analysis of 25,000 card transactions (130 fraud cases, ~0.5%) to understand where fraud concentrates and which detection approaches work best. Built with Python (pandas, scikit-learn).

## Key findings
- **Missing device trust score is the strongest signal.** 331 transactions had no device score, yet they contain 61 of the 130 fraud cases. Dropping those rows would have thrown away almost half the fraud.
- **Simple amount-based rules work poorly.** Z-score and IQR flags on `amount` have precision of roughly 0.7–2% (see `data/flag_method_metrics.csv`).
- **Models need the missing-value flag.** Logistic regression with the flag reaches test AUC 0.76 / AP 0.36; without it, AP falls to 0.01 (see `data/model_metrics.csv`).
- Fraud rate is highest in Luxury (0.88%) and Gaming (0.76%) categories.

## Repository structure
```
notebooks/Fraud_Analysis.ipynb          Full analysis (cleaning, EDA, rule flags, models)
data/fraud_clean_for_powerbi.csv        Cleaned dataset with engineered features and model scores
data/flag_method_metrics.csv            Precision/recall/lift for each rule-based flag
data/model_metrics.csv                  Cross-validated and test metrics for each model
```

## How to run
```bash
git clone <your-repo-url>
cd fraud-analysis
pip install -r requirements.txt
jupyter notebook notebooks/Fraud_Analysis.ipynb
```
In the notebook, set `DATA_PATH` to `../data/fraud_clean_for_powerbi.csv`, then Run All.

## Methods
1. Data understanding and summary statistics
2. Cleaning: missing device scores imputed and flagged, outliers handled (IQR, Z-score, log transform, winsorising)
3. Rule-based flags compared on precision, recall and lift
4. Logistic regression, random forest and gradient boosting, with and without the missing flag, evaluated with stratified CV and a held-out test set
