"""Interactive dashboard, scoring and retention suggestions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

from src.predict import predict
from src.preprocessing import CATEGORICAL, MODEL, NUMERIC, clean_features, load_data, split_data

st.set_page_config(page_title="Telco Churn", page_icon="📊", layout="wide")
st.sidebar.title("Telco Churn")
page = st.sidebar.radio("Navigation", [
    "Dashboard", "Customer Prediction", "Risk Analysis", "Retention Recommendations",
])
st.title(page)


@st.cache_resource
def load_model(modified_at):
    return joblib.load(MODEL)


@st.cache_data
def dashboard_data():
    return load_data()


@st.cache_data
def training_categories():
    train, _, _, _ = split_data()
    clean = clean_features(train)
    return {column: sorted(clean[column].dropna().unique()) for column in CATEGORICAL}


if not MODEL.exists():
    st.info("Train the model with python -m src.train, then reload this page.")
    st.stop()

artifact = load_model(MODEL.stat().st_mtime)
threshold = artifact["threshold"]
st.sidebar.caption(f"{artifact['name']} · decision threshold {threshold:.1%}")

if page == "Dashboard":
    features, target = dashboard_data()
    active = features.loc[target.eq(0)]
    flagged = predict(active, artifact)["prediction"].eq("Churn").sum()
    columns = st.columns(4)
    for column, label, value in zip(
        columns, ["Total customers", "Observed churn rate", "Observed churn", "Active profiles flagged"],
        [f"{len(features):,}", f"{target.mean():.1%}", f"{target.sum():,}", f"{flagged:,}"],
    ):
        column.metric(label, value)
    st.caption("Historical dataset. Flagged counts include training profiles and illustrate scoring.")
    left, right = st.columns(2)
    for column, feature in [(left, "Contract"), (right, "InternetService")]:
        column.subheader(f"Observed churn by {feature.lower().replace('internetservice', 'internet service')}")
        column.bar_chart(features.assign(Churn=target).groupby(feature)["Churn"].mean())
elif page == "Customer Prediction":
    options = training_categories()
    values = {}
    with st.form("customer_form"):
        columns = st.columns(3)
        for index, field in enumerate((*NUMERIC, *CATEGORICAL)):
            with columns[index % len(columns)]:
                if field in NUMERIC:
                    values[field] = st.number_input(
                        field, min_value=0.0, value=float(artifact["reference"][field]),
                        step=1.0 if field == "tenure" else 0.01,
                    )
                else:
                    choices = options[field]
                    values[field] = st.selectbox(
                        field, choices, index=choices.index(artifact["reference"][field]),
                    )
        submitted = st.form_submit_button("Estimate churn risk", type="primary")
    if submitted:
        if not values["tenure"].is_integer():
            st.error("Enter tenure as a whole number of months.")
            st.stop()
        st.session_state["customer"] = values
    if "customer" in st.session_state:
        result = predict(pd.DataFrame([st.session_state["customer"]]), artifact).iloc[0]
        score = result["churn_probability"]
        risk = "High" if score >= threshold else "Medium" if score >= threshold / 2 else "Low"
        for column, label, value in zip(
            st.columns(3), ["Prediction", "Estimated churn probability", "Risk tier"],
            [result["prediction"], f"{score:.1%}", risk],
        ):
            column.metric(label, value)
        st.caption("Risk tiers use the model threshold and half the threshold as illustrative cutoffs.")
elif page == "Risk Analysis":
    st.subheader("Global feature importance")
    st.bar_chart(pd.Series(artifact["importance"]).head(10), horizontal=True)
    st.caption("Mean decrease in holdout average precision after shuffling each feature.")
    if "customer" in st.session_state:
        st.subheader("Sensitivity for the scored profile")
        customer = st.session_state["customer"]
        scenarios = [customer] + [
            {**customer, field: artifact["reference"][field]} for field in artifact["importance"]
        ]
        scores = predict(pd.DataFrame(scenarios), artifact)["churn_probability"].to_numpy()
        effects = pd.Series(scores[0] - scores[1:], index=artifact["importance"].keys())
        st.bar_chart(effects.sort_values(key=lambda values: values.abs(), ascending=False).head(8),
                     horizontal=True)
        st.caption("Score change versus a training reference value, one input at a time. "
                   "Correlated inputs may produce unlikely profiles.")
    else:
        st.info("Score a profile on Customer Prediction to see its sensitivity analysis.")
else:
    st.caption("These suggestions are starting points for a retention conversation.")
    customer = st.session_state.get("customer")
    if customer is None:
        st.info("Score a profile on Customer Prediction to get tailored suggestions.")
        st.stop()
    if customer["Contract"] == "Month-to-month":
        st.write("Discuss longer plans with customers who value predictable pricing.")
    if customer["tenure"] <= 6:
        st.write("Offer an onboarding check-in and confirm that the service meets expectations.")
    if customer["InternetService"] != "No" and customer["TechSupport"] == "No":
        st.write("Ask about connectivity or setup issues and explain support options.")
    if customer["MonthlyCharges"] > artifact["reference"]["MonthlyCharges"]:
        st.write("Review usage and compare the current bill with suitable plans.")
    st.write("Ask about satisfaction and record the customer's preferred follow-up.")

