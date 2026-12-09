# Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.62-red)

This project estimates customer churn risk from a historical telecommunications dataset. The business goal is to identify customers for retention outreach while limiting the number of false alerts.

## Data and exploratory analysis

The IBM Telco Customer Churn sample, distributed on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), contains 7,043 customer records, 19 predictors, a customer identifier and the churn label. The historical churn prevalence is 26.5%. Download the CSV separately and place it at the project root under its original name, WA_Fn-UseC_-Telco-Customer-Churn.csv. The data and trained binary are excluded from Git.

The exploratory notebook preserves the original data audit and uses the training partition for outcome-linked plots. In the training set, churn was 42.7% for monthly contracts, 11.1% for one-year contracts and 2.9% for two-year contracts. Median tenure was 10 months among churned customers and 38 months among retained customers. Fiber and electronic-check groups had higher observed churn rates. These are cohort associations.

## Preprocessing and feature engineering

The loader drops identical records, checks customer identifiers and validates the target. The pipeline removes identifiers by selecting only predictor columns, normalizes blanks, validates numeric inputs, and sets missing cumulative charges to zero for customers with zero tenure. The dataset contains 11 such rows. Other missing entries are imputed within each training fold. Categorical values are one-hot encoded, with unseen categories supported. Numeric scaling is applied to distance- and regularization-sensitive models. Plausible extremes are retained.

The feature experiment compares tenure bands and the number of subscribed services against the same predictors without engineered features. The service count covers phone and listed internet add-ons. The monthly charge is already available, and cumulative charges divided by tenure would add closely related information while being undefined at zero tenure.

## Model training and evaluation

The stratified 80/20 split uses seed 42. Five-fold stratified cross-validation compares logistic regression, decision tree, random forest, KNN, SVM and XGBoost when installed. Grid search uses average precision on two shortlisted models and considers class weighting where supported. The decision threshold is selected from training out-of-fold scores to maximize recall while targeting at least 50% precision by default. The threshold and configuration are fixed before final evaluation. Cross-validation scores used in selection can be optimistic, particularly after tuning. The positive class accounts for about one quarter of the data. This project evaluates class weights and threshold adjustment. Plain SMOTE after one-hot encoding can interpolate between mutually exclusive categories, so synthetic resampling was left out.

The evaluation reports accuracy, precision, recall, F1, ROC-AUC, trapezoidal PR-AUC and average precision (AP). AP summarizes the precision–recall curve with a stepwise weighting. See [validation](reports/validation.csv), [holdout](reports/holdout.csv), [classification reports](reports/classification_reports.json) and [figures](reports/figures/).

## Holdout results

**Selected model:** Logistic Regression + features, with a threshold of 23.1%. It detected 82.1% of churners at 49.4% precision on the 1,409-customer holdout.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.500 | 0.806 | 0.657 | 0.559 | 0.604 | 0.842 | 0.633 | 0.634 |
| Decision Tree | 0.500 | 0.716 | 0.466 | 0.481 | 0.474 | 0.641 | 0.543 | 0.363 |
| Random Forest | 0.500 | 0.779 | 0.603 | 0.495 | 0.543 | 0.820 | 0.603 | 0.601 |
| K-Nearest Neighbors | 0.500 | 0.757 | 0.542 | 0.553 | 0.548 | 0.788 | 0.596 | 0.537 |
| Support Vector Machine | 0.500 | 0.793 | 0.661 | 0.449 | 0.535 | 0.793 | 0.617 | 0.618 |
| Logistic Regression + features | 0.231 | 0.729 | 0.494 | 0.821 | 0.616 | 0.845 | 0.649 | 0.650 |

The strongest holdout permutation importances were tenure, internet service and monthly charges. In selection cross-validation, adding tenure bands and service count raised logistic regression average precision from 0.658 to 0.662. The grid search did not improve that configuration. For the SVM with engineered features, average precision rose from 0.636 to 0.641 after tuning. The selected operating point reached 83.6% recall at 50.0% precision in selection cross-validation.

## Explainability

Holdout permutation importance measures how much average precision falls when a raw feature is shuffled. Correlated fields can share predictive information. The baseline logistic regression coefficients describe direction and magnitude on the encoded and scaled input space. The app compares an individual customer's score with scores obtained by changing one input to its training reference value. These comparisons describe model behavior and do not establish a causal effect or the benefit of a retention action.

## Application preview

The dashboard summarizes historical churn and flags retained profiles using the model threshold. Customer Prediction scores one profile. Risk Analysis presents aggregate importance and profile sensitivity. Retention Recommendations suggests conversation topics based on the profile.

## Project layout

| Path | Purpose |
| --- | --- |
| 01_exploration_churn.ipynb | Preserved data audit, EDA and modeling walkthrough |
| src/ | Data validation, preprocessing, training, evaluation and CSV inference |
| app/ | Streamlit dashboard and scoring |
| tests/ | Model reload and inference checks |
| reports/ | Metrics, interpretation tables and figures |
| models/ | Locally generated Joblib artifact |

## Installation and usage

Use Python 3.14. From the project root, after downloading the dataset:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.train
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

For CSV inference, run `python -m src.predict new_customers.csv` in the same environment. Supply the 19 original predictors in the input CSV. The output gives the predicted class and churn probability. Load only artifacts you generated or obtained from a trusted source.

## Future improvements

Validate on later customer cohorts, assess probability calibration and subgroup performance, and choose an outreach threshold from measured retention costs and benefits.

