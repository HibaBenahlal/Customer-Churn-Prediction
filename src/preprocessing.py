"""Dataset validation and transformations shared by training and inference."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL = ROOT / "models/best_model.joblib"
NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL = (
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
)
FEATURES = (*NUMERIC, *CATEGORICAL)
SERVICES = (
    "PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
)


def clean_features(frame):
    clean = frame.loc[:, list(FEATURES)].copy()
    for column in CATEGORICAL:
        values = clean[column].astype("string").str.strip().replace("", pd.NA)
        clean[column] = values.to_numpy(dtype=object, na_value=np.nan)
    for column in NUMERIC:
        values = pd.to_numeric(clean[column], errors="coerce").astype(float)
        if (values.dropna() < 0).any() or np.isinf(values).any():
            raise ValueError(f"Invalid values in {column}: expected finite nonnegative values")
        clean[column] = values
    new_accounts = clean["tenure"].eq(0) & clean["TotalCharges"].isna()
    clean.loc[new_accounts, "TotalCharges"] = 0
    return clean


def engineer_features(frame, enabled=False):
    clean = clean_features(frame)
    if enabled:
        services = clean[list(SERVICES)]
        clean["SubscribedServices"] = services.eq("Yes").sum(axis=1).where(
            services.notna().all(axis=1)
        )
        clean["TenureGroup"] = pd.cut(
            clean["tenure"], [-1, 6, 12, 24, 48, np.inf],
            labels=["0–6", "7–12", "13–24", "25–48", "49+"],
        ).astype(object)
    return clean


def make_preprocessor(engineered=False, scale=True):
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler() if scale else "passthrough",
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return make_pipeline(
        FunctionTransformer(engineer_features, kw_args={"enabled": engineered}),
        ColumnTransformer([
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_include=object)),
        ]),
    )


def load_data(path=DATA):
    frame = pd.read_csv(path)
    for column in ("customerID", "Churn"):
        frame[column] = frame[column].str.strip()
    frame = frame.drop_duplicates()
    if frame["customerID"].isna().any() or frame["customerID"].eq("").any():
        raise ValueError("Each row must have a customerID")
    if frame["customerID"].duplicated().any():
        raise ValueError("Conflicting rows share a customerID")
    target = frame["Churn"].map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Churn must be Yes or No")
    return frame.loc[:, list(FEATURES)], target.astype(int)


def split_data(path=DATA):
    features, target = load_data(path)
    return train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

