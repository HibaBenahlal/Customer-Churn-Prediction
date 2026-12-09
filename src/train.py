"""Train, select and evaluate customer churn classifiers."""
import argparse
import json
from importlib.util import find_spec

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import metrics, save_figures
from src.preprocessing import MODEL, ROOT, clean_features, split_data

REPORTS = ROOT / "reports"


def candidates():
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {
            "C": [0.1, 1, 10], "class_weight": [None, "balanced"],
        }, True),
        "Decision Tree": (DecisionTreeClassifier(random_state=42), {
            "max_depth": [4, 8], "class_weight": [None, "balanced"],
        }, False),
        "Random Forest": (RandomForestClassifier(n_estimators=120, random_state=42), {
            "min_samples_leaf": [3, 10], "class_weight": [None, "balanced"],
        }, False),
        "K-Nearest Neighbors": (KNeighborsClassifier(), {
            "n_neighbors": [15, 35, 65], "weights": ["uniform", "distance"],
        }, True),
        "Support Vector Machine": (SVC(probability=True, random_state=42), {
            "C": [0.1, 1, 5], "class_weight": [None, "balanced"],
        }, True),
    }
    if find_spec("xgboost"):
        from xgboost import XGBClassifier

        models["XGBoost"] = (XGBClassifier(random_state=42, n_jobs=1), {
            "max_depth": [2, 4], "n_estimators": [100, 200],
        }, False)
    return models


def threshold_for(target, probability, minimum_precision=0.5):
    precision, recall, thresholds = precision_recall_curve(target, probability)
    eligible = np.flatnonzero(precision[:-1] >= minimum_precision)
    if not len(eligible):
        return 0.5
    # Maximize recall subject to the outreach precision target.
    return float(thresholds[eligible[np.argmax(recall[eligible])]])


def train(minimum_precision):
    from src.preprocessing import make_preprocessor

    x_train, x_test, y_train, y_test = split_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    entries = {}
    validation = []
    options = candidates()
    for name, (estimator, _, scale) in options.items():
        print(f"Training {name}", flush=True)
        for engineered in (False, True):
            label = f"{name} + features" if engineered else name
            pipeline = make_pipeline(make_preprocessor(engineered, scale), clone(estimator))
            scores = cross_val_predict(pipeline, x_train, y_train, cv=cv,
                                       method="predict_proba")[:, 1]
            validation.append({"model": label, **metrics(y_train, scores)})
            entries[label] = (pipeline, scores)

    ranked = sorted(validation, key=lambda row: row["average_precision"], reverse=True)
    tuned_names = set()
    for row in ranked:
        label = row["model"]
        name = label.removesuffix(" + features")
        if name in tuned_names:
            continue
        tuned_names.add(name)
        pipeline, _ = entries[label]
        estimator, parameters, _ = options[name]
        prefix = estimator.__class__.__name__.lower()
        search = GridSearchCV(
            pipeline, {f"{prefix}__{key}": value for key, value in parameters.items()},
            cv=cv, scoring="average_precision",
        )
        search.fit(x_train, y_train)
        tuned = search.best_estimator_
        scores = cross_val_predict(tuned, x_train, y_train, cv=cv,
                                   method="predict_proba")[:, 1]
        tuned_label = label + " tuned"
        validation.append({"model": tuned_label, **metrics(y_train, scores)})
        entries[tuned_label] = (tuned, scores)
        if len(tuned_names) == 2:
            break

    eligible = []
    for row in validation:
        label = row["model"]
        _, scores = entries[label]
        threshold = threshold_for(y_train, scores, minimum_precision)
        operating = metrics(y_train, scores, threshold)
        row.update(threshold=threshold, operating_recall=operating["recall"],
                   operating_precision=operating["precision"])
        if operating["precision"] >= minimum_precision:
            eligible.append(row)
    best = max(eligible, key=lambda row: (row["operating_recall"], row["average_precision"])) \
        if eligible else max(validation, key=lambda row: row["average_precision"])
    winner = best["model"]
    REPORTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    pd.DataFrame(validation).to_csv(REPORTS / "validation.csv", index=False)
    results, predictions, reports = [], {}, {}
    # Holdout access begins after model, parameters and operating threshold are frozen.
    labels = list(options)
    if winner not in labels:
        labels.append(winner)
    for label in labels:
        pipeline, _ = entries[label]
        pipeline.fit(x_train, y_train)
        threshold = best["threshold"] if label == winner else 0.5
        probability = pipeline.predict_proba(x_test)[:, 1]
        predictions[label] = (probability, threshold)
        results.append({"model": label, "threshold": threshold,
                        **metrics(y_test, probability, threshold)})
        reports[label] = classification_report(
            y_test, probability >= threshold, target_names=["No Churn", "Churn"],
            output_dict=True, zero_division=0,
        )
    table = pd.DataFrame(results)
    table.to_csv(REPORTS / "holdout.csv", index=False)
    (REPORTS / "classification_reports.json").write_text(json.dumps(reports, indent=2))
    save_figures(y_test, predictions, table, REPORTS / "figures")

    pipeline = entries[winner][0]
    importance = permutation_importance(
        pipeline, x_test, y_test, scoring="average_precision", n_repeats=5, random_state=42,
    )
    factors = pd.Series(importance.importances_mean, index=x_test.columns).sort_values(
        ascending=False
    )
    factors.rename("average_precision_drop").to_csv(REPORTS / "feature_importance.csv")
    logistic = entries["Logistic Regression"][0]
    transformed_names = logistic[0][-1].get_feature_names_out()
    pd.Series(logistic[-1].coef_[0], index=transformed_names, name="coefficient").sort_values(
        key=lambda values: values.abs(), ascending=False
    ).to_csv(REPORTS / "logistic_coefficients.csv")
    reference = clean_features(x_train)
    numeric = reference.select_dtypes(include="number")
    values = {**numeric.median().to_dict(), **reference.drop(columns=numeric.columns).mode().iloc[0].to_dict()}
    artifact = {
        "pipeline": pipeline, "threshold": best["threshold"], "name": winner,
        "reference": values, "importance": factors.to_dict(),
    }
    joblib.dump(artifact, MODEL)
    reloaded = joblib.load(MODEL)
    np.testing.assert_array_equal(
        predictions[winner][0], reloaded["pipeline"].predict_proba(x_test)[:, 1]
    )
    print(f"Selected: {winner}; threshold {best['threshold']:.4f}", flush=True)
    print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum-precision", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.minimum_precision <= 1:
        parser.error("--minimum-precision must be greater than 0 and at most 1")
    train(args.minimum_precision)

