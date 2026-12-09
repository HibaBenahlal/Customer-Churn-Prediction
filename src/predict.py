"""Predict using the trusted model artifact produced by src.train."""
import argparse

import joblib
import pandas as pd

from src.preprocessing import MODEL


def predict(frame, artifact):
    probability = artifact["pipeline"].predict_proba(frame)[:, 1]
    threshold = artifact["threshold"]
    return pd.DataFrame({
        "prediction": ["Churn" if score >= threshold else "No Churn" for score in probability],
        "churn_probability": probability,
    }, index=frame.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV with the original feature columns")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    print(predict(pd.read_csv(args.csv), joblib.load(args.model)).to_csv(index=False, lineterminator="\n"), end="")


if __name__ == "__main__":
    main()

