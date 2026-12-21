"""
Customer Churn Predictor: a small Streamlit web app.

How it works (in plain words):
1. When the app starts, it reads the Telco dataset and trains a Logistic Regression model.
2. You enter a customer's details on the left.
3. The model estimates the chance that this customer will churn (cancel).
4. The app also shows which details push the risk up or down.

Run locally:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


# ----------------------------------------------------------------------------
# 1. Data and model (cached, so this runs only once when the app starts)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna().copy()                      # 11 rows with blank TotalCharges
    df = df.drop(columns=["customerID"])         # just a label
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # TotalCharges is basically tenure x monthly charges, so we leave it out.
    # This keeps the app simple: the user does not have to type a number we could calculate.
    df = df.drop(columns=["TotalCharges"])
    return df


def make_pipeline(num_cols, cat_cols) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    # No class_weight here on purpose: this keeps the predicted probabilities realistic
    # (the average customer has about a 27% chance, like in the real data).
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])


@st.cache_resource
def train_model():
    df = load_data()
    X, y = df.drop(columns="Churn"), df["Churn"]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    # Honest score: train on 80%, test on the 20% the model has not seen
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    check = make_pipeline(num_cols, cat_cols).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, check.predict_proba(X_te)[:, 1])

    # Final model used by the app: trained on all the data
    pipe = make_pipeline(num_cols, cat_cols).fit(X, y)

    # Helpers for the "reasons" panel
    prep = pipe.named_steps["prep"]
    names = prep.get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    Xt = prep.transform(X)
    mean_contrib = (Xt * coefs).mean(axis=0)     # what an "average customer" contributes

    # Which original column does each model column belong to?
    owner = []
    for n in names:
        if n.startswith("num__"):
            owner.append(n[len("num__"):])
        else:
            owner.append(next(c for c in cat_cols if n.startswith(f"cat__{c}_")))

    return {
        "pipe": pipe, "auc": auc, "owner": np.array(owner), "coefs": coefs,
        "mean_contrib": mean_contrib, "base_rate": float(y.mean()), "n": len(df),
        "columns": X.columns.tolist(),
    }


def explain(bundle, row: pd.DataFrame) -> pd.Series:
    """How much does each customer detail push the risk up (+) or down (-)
    compared with an average customer? (log-odds scale, summed per original column)"""
    xt = bundle["pipe"].named_steps["prep"].transform(row)[0]
    contrib = xt * bundle["coefs"] - bundle["mean_contrib"]
    return pd.Series(contrib).groupby(bundle["owner"]).sum()


FRIENDLY = {
    "tenure": "Months with company", "MonthlyCharges": "Monthly charges",
    "SeniorCitizen": "Senior citizen", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
}


def label(col: str) -> str:
    return FRIENDLY.get(col, col)


# ----------------------------------------------------------------------------
# 2. Page
# ----------------------------------------------------------------------------
bundle = train_model()

st.title("📉 Customer Churn Predictor")
st.caption(
    "Enter a telecom customer's details to estimate the chance they will cancel. "
    "An educational demo trained on the public IBM Telco dataset."
)

left, right = st.columns([3, 2], gap="large")

# ---- Inputs ----
with left:
    st.subheader("Customer details")

    st.markdown("**Account**")
    a1, a2 = st.columns(2)
    contract = a1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = a2.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    tenure = a1.slider("Months with company", 1, 72, 12)
    monthly = a2.slider("Monthly charges ($)", 18.0, 120.0, 70.0, step=0.5)
    paperless = a1.selectbox("Paperless billing", ["Yes", "No"])

    st.markdown("**Services**")
    s1, s2, s3 = st.columns(3)
    phone = s1.selectbox("Phone service", ["Yes", "No"])
    lines_opts = ["No phone service"] if phone == "No" else ["No", "Yes"]
    lines = s2.selectbox("Multiple lines", lines_opts)
    internet = s3.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

    addon_opts = ["No internet service"] if internet == "No" else ["No", "Yes"]
    o1, o2, o3 = st.columns(3)
    security = o1.selectbox("Online security", addon_opts)
    backup = o2.selectbox("Online backup", addon_opts)
    protection = o3.selectbox("Device protection", addon_opts)
    o4, o5, o6 = st.columns(3)
    support = o4.selectbox("Tech support", addon_opts)
    tv = o5.selectbox("Streaming TV", addon_opts)
    movies = o6.selectbox("Streaming movies", addon_opts)

    st.markdown("**About the customer**")
    c1, c2, c3, c4 = st.columns(4)
    gender = c1.selectbox("Gender", ["Female", "Male"])
    senior = c2.selectbox("Senior citizen", ["No", "Yes"])
    partner = c3.selectbox("Partner", ["No", "Yes"])
    dependents = c4.selectbox("Dependents", ["No", "Yes"])

row = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
    "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
    "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
    "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
    "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
    "PaymentMethod": payment, "MonthlyCharges": monthly,
}])[bundle["columns"]]

prob = float(bundle["pipe"].predict_proba(row)[0, 1])

# ---- Results ----
with right:
    st.subheader("Prediction")
    st.metric("Chance of churning", f"{prob:.0%}",
              delta=f"{(prob - bundle['base_rate']) * 100:+.0f} pts vs average customer ({bundle['base_rate']:.0%})",
              delta_color="inverse")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= 0.5:
        st.error("🔴 **High risk.** This customer is more likely to leave than to stay.")
    elif prob >= 0.2:
        st.warning("🟠 **Medium risk.** Worth keeping an eye on.")
    else:
        st.success("🟢 **Low risk.** This customer is likely to stay.")

    st.markdown("#### Why?")
    st.caption(
        "Compared with an average customer, these details matter most. The model weighs all "
        "details together, so one detail (such as price, which is tied to the services chosen) "
        "can look different from the simple charts in the notebook."
    )
    effects = explain(bundle, row).sort_values()
    up = effects[effects > 0.05].sort_values(ascending=False).head(3)
    down = effects[effects < -0.05].head(3)

    values = row.iloc[0].to_dict()

    def show(series, icon):
        for col in series.index:
            v = values[col]
            v = f"{v:g}" if isinstance(v, (int, float)) else v
            st.markdown(f"{icon} **{label(col)}:** {v}")

    if len(up):
        st.markdown("**Raises the risk**")
        show(up, "⬆️")
    if len(down):
        st.markdown("**Lowers the risk**")
        show(down, "⬇️")
    if not len(up) and not len(down):
        st.write("This customer looks very close to the average customer.")

    with st.expander("About this model"):
        st.write(
            f"- **Model:** Logistic Regression, trained on {bundle['n']:,} customers\n"
            f"- **Test ROC-AUC:** {bundle['auc']:.2f} (on customers the model had not seen)\n"
            f"- **Average churn in the data:** {bundle['base_rate']:.0%}\n"
            "- The 'Why?' panel shows correlations in the data, **not proof of cause**.\n"
            "- This is a learning project and should not be used for real business decisions."
        )
