import pandas as pd
import streamlit as st

from src.predict import explain_customer, retention_actions, risk_level
from src.preprocess import FEATURES
from src.segments import EXAMPLE_CUSTOMERS, tenure_band
from src.train_model import train_all

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.2rem; max-width: 1400px;}
      [data-testid="stMetric"] {
        background: linear-gradient(135deg, #ffffff, #eef4ff);
        border: 1px solid #dbe7ff; border-radius: 16px;
        padding: 16px 18px; box-shadow: 0 6px 18px rgba(15, 40, 90, 0.08);
      }
      [data-testid="stMetricLabel"] {font-weight: 700; color: #31517d;}
      [data-testid="stMetricValue"] {color: #0b2545;}
      section[data-testid="stSidebar"] {background: linear-gradient(180deg,#0b2545,#13315c);}
      section[data-testid="stSidebar"] * {color: #eef4ff !important;}
      .hero {
        background: linear-gradient(90deg,#0b2545,#1363df,#47b5ff);
        padding: 28px 30px; border-radius: 20px; color: white;
        box-shadow: 0 12px 30px rgba(19,99,223,.28); margin-bottom: 18px;
      }
      .hero h1 {margin:0; font-size:2.2rem;}
      .hero p {margin:8px 0 0; opacity:.94; font-size:1.02rem;}
      .panel {
        background:#ffffff; border:1px solid #e2e8f0; border-radius:16px;
        padding:18px; box-shadow:0 6px 18px rgba(15,40,90,.06);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training models...")
def load_models():
    return train_all()


models, results, df = load_models()
best = max(results, key=lambda row: row["f1"])
model = models[best["model"]]

with st.sidebar:
    st.markdown("## 📉 Churn Analytics")
    st.markdown("**Goal:** find customers likely to leave and act before they churn.")
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown(f"- Customers: **{len(df):,}**")
    st.markdown(f"- Churn rate: **{100 * (df['Churn'] == 'Yes').mean():.1f}%**")
    st.markdown(f"- Best model: **{best['model']}**")
    st.markdown("---")
    st.markdown("**How to demo**")
    st.markdown("1. Pick a real example customer")
    st.markdown("2. Show churn probability and reasons")
    st.markdown("3. Show retention actions")
    st.markdown("4. Show high-risk customer list")

st.markdown(
    """
    <div class="hero">
      <h1>📉 Customer Churn Prediction</h1>
      <p>Machine-learning retention dashboard · Risk scoring · Customer segments · Actionable insights</p>
    </div>
    """,
    unsafe_allow_html=True,
)

churn_rate = 100 * (df["Churn"] == "Yes").mean()
monthly_at_risk = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(df):,}")
c2.metric("Churned customers", f"{(df['Churn'] == 'Yes').sum():,}")
c3.metric("Churn rate", f"{churn_rate:.1f}%")
c4.metric("Monthly revenue churned", f"${monthly_at_risk:,.0f}")

st.subheader("👤 Real example customers")
st.caption("Pick a realistic customer profile, then change any value to see the risk move.")
example_name = st.selectbox("Example customer", list(EXAMPLE_CUSTOMERS), key="example")
example = EXAMPLE_CUSTOMERS[example_name]
key = example_name.split("—")[0].strip().lower()

left, right = st.columns(2)
with left:
    tenure = st.slider("Tenure (months)", 0, 72, int(example["tenure"]), key=f"tenure-{key}")
    monthly = st.slider("Monthly charges ($)", 18.0, 120.0, float(example["MonthlyCharges"]), key=f"monthly-{key}")
    total = st.number_input("Total charges ($)", min_value=0.0, value=float(example["TotalCharges"]), key=f"total-{key}")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"],
                            index=["Month-to-month", "One year", "Two year"].index(example["Contract"]), key=f"contract-{key}")
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"],
                            index=["Fiber optic", "DSL", "No"].index(example["InternetService"]), key=f"internet-{key}")
    payment_options = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    payment = st.selectbox("Payment method", payment_options, index=payment_options.index(example["PaymentMethod"]), key=f"payment-{key}")
with right:
    def pick(label, options, field):
        return st.selectbox(label, options, index=options.index(example[field]), key=f"{field}-{key}")

    gender = pick("Gender", ["Female", "Male"], "gender")
    senior = pick("Senior citizen", [0, 1], "SeniorCitizen")
    partner = pick("Partner", ["Yes", "No"], "Partner")
    dependents = pick("Dependents", ["Yes", "No"], "Dependents")
    phone = pick("Phone service", ["Yes", "No"], "PhoneService")
    multiple = pick("Multiple lines", ["Yes", "No", "No phone service"], "MultipleLines")
    security = pick("Online security", ["Yes", "No", "No internet service"], "OnlineSecurity")
    backup = pick("Online backup", ["Yes", "No", "No internet service"], "OnlineBackup")
    protection = pick("Device protection", ["Yes", "No", "No internet service"], "DeviceProtection")
    support = pick("Tech support", ["Yes", "No", "No internet service"], "TechSupport")
    tv = pick("Streaming TV", ["Yes", "No", "No internet service"], "StreamingTV")
    movies = pick("Streaming movies", ["Yes", "No", "No internet service"], "StreamingMovies")
    paperless = pick("Paperless billing", ["Yes", "No"], "PaperlessBilling")

customer = {
    "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
    "gender": gender, "SeniorCitizen": senior, "Partner": partner,
    "Dependents": dependents, "PhoneService": phone, "MultipleLines": multiple,
    "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
    "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
    "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
    "PaymentMethod": payment,
}
probability = float(model.predict_proba(pd.DataFrame([customer], columns=FEATURES))[0, 1])
level = risk_level(probability)
icon = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟢"}[level]
colour = {"HIGH": "#dc2626", "MEDIUM": "#ea580c", "LOW": "#16a34a"}[level]

st.markdown(
    f"""
    <div class="panel" style="border-left:8px solid {colour}">
      <h3 style="margin:0">{icon} {example_name}</h3>
      <p style="font-size:1.35rem;margin:8px 0"><b>Churn probability: {probability * 100:.1f}%</b> · {level} RISK</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.progress(probability)

a, b = st.columns(2)
with a:
    st.markdown("#### Why this risk?")
    for reason in explain_customer(customer):
        st.write(f"- {reason}")
with b:
    st.markdown("#### Retention actions")
    for action in retention_actions(level):
        st.write(f"- {action}")

st.divider()
st.subheader("📊 Customer segment insights")
chart_data = df.copy()
chart_data["churned"] = (chart_data["Churn"] == "Yes").astype(int)
chart_data["tenure_band"] = chart_data["tenure"].apply(tenure_band)
x, y, z = st.columns(3)
with x:
    st.markdown("**Churn rate by contract**")
    st.bar_chart(chart_data.groupby("Contract")["churned"].mean() * 100, color="#1363df")
with y:
    st.markdown("**Churn rate by tenure**")
    order = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]
    st.bar_chart(chart_data.groupby("tenure_band")["churned"].mean().reindex(order) * 100, color="#47b5ff")
with z:
    st.markdown("**Churn rate by internet service**")
    st.bar_chart(chart_data.groupby("InternetService")["churned"].mean() * 100, color="#0b2545")

st.subheader("🚨 Highest-risk customers in the dataset")
scored = df.copy()
scored["churn_probability"] = model.predict_proba(scored[FEATURES])[:, 1]
top = scored.sort_values("churn_probability", ascending=False).head(10)
st.dataframe(
    top[["customerID", "tenure", "Contract", "InternetService", "MonthlyCharges", "churn_probability"]]
    .assign(churn_probability=lambda d: (d["churn_probability"] * 100).round(1))
    .rename(columns={"churn_probability": "churn risk %"}),
    use_container_width=True,
)
retention_list = scored.sort_values("churn_probability", ascending=False).head(100)
st.download_button(
    "⬇️ Download top-100 retention call list (CSV)",
    retention_list[["customerID", "tenure", "Contract", "MonthlyCharges", "churn_probability"]].to_csv(index=False),
    file_name="retention_call_list.csv",
    mime="text/csv",
)

st.subheader("🤖 Model comparison (held-out test data)")
st.dataframe(pd.DataFrame(results).round(3), use_container_width=True)
st.caption(
    "Recall matters most: missing a customer who will churn costs more than "
    "giving an offer to a customer who would have stayed."
)
