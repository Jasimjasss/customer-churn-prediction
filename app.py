import pandas as pd
import streamlit as st

from src.predict import explain_customer, retention_actions, risk_level
from src.preprocess import FEATURES
from src.train_model import train_all

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")


@st.cache_resource(show_spinner="Training models...")
def load_models():
    return train_all()


models, results, df = load_models()
best = max(results, key=lambda row: row["f1"])
model = models[best["model"]]

st.markdown(
    """
    <div style="background:linear-gradient(90deg,#0f2027,#203a43,#2c5364);padding:22px;border-radius:16px;color:white">
      <h1 style="margin:0">📉 Customer Churn Prediction</h1>
      <p style="margin:6px 0 0">Predict which customers may leave, understand why, and act early to retain them.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

churn_rate = 100 * (df["Churn"] == "Yes").mean()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(df):,}")
c2.metric("Churned customers", f"{(df['Churn'] == 'Yes').sum():,}")
c3.metric("Churn rate", f"{churn_rate:.1f}%")
c4.metric("Best model F1", f"{best['f1']:.3f}", best["model"])

st.subheader("🔍 Check one customer")
left, right = st.columns(2)
with left:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.slider("Monthly charges", 18.0, 120.0, 70.0)
    total = st.number_input("Total charges", min_value=0.0, value=float(tenure * monthly))
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
with right:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multiple = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"])
    security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
    backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
    protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
    support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])

customer = {
    "tenure": tenure,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": security,
    "OnlineBackup": backup,
    "DeviceProtection": protection,
    "TechSupport": support,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
}
probability = float(model.predict_proba(pd.DataFrame([customer], columns=FEATURES))[0, 1])
level = risk_level(probability)
icon = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}[level]

st.markdown(f"### {icon} Churn probability: {probability * 100:.1f}% — {level} RISK")
st.progress(probability)

a, b = st.columns(2)
with a:
    st.markdown("**Why this risk?**")
    for reason in explain_customer(customer):
        st.write(f"- {reason}")
with b:
    st.markdown("**Retention actions**")
    for action in retention_actions(level):
        st.write(f"- {action}")

st.divider()
st.subheader("📊 What the data says")
chart_data = df.copy()
chart_data["churned"] = (chart_data["Churn"] == "Yes").astype(int)
x, y, z = st.columns(3)
with x:
    st.markdown("**Churn rate by contract**")
    st.bar_chart(chart_data.groupby("Contract")["churned"].mean() * 100)
with y:
    st.markdown("**Churn rate by internet service**")
    st.bar_chart(chart_data.groupby("InternetService")["churned"].mean() * 100)
with z:
    st.markdown("**Churn rate by payment method**")
    st.bar_chart(chart_data.groupby("PaymentMethod")["churned"].mean() * 100)

st.subheader("🤖 Model comparison (measured on held-out test data)")
st.dataframe(pd.DataFrame(results).round(3), use_container_width=True)
st.caption(
    "Recall matters here: missing a customer who will churn costs more than "
    "giving an offer to a customer who would have stayed."
)
