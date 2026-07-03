"""Streamlit app: enter customer details, get a churn probability.

Run from the repo root:  streamlit run app.py
"""
import streamlit as st

from src.predict import load_pipeline, predict_churn_probability

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource
def get_pipeline():
    return load_pipeline()


st.title("📉 Telco Customer Churn Predictor")
st.caption(
    "Enter a customer's details and get the model's probability that they "
    "will churn. Trained on the Kaggle Telco Customer Churn dataset."
)

with st.form("customer_form"):
    st.subheader("Account")
    col1, col2, col3 = st.columns(3)
    with col1:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
    with col2:
        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.05
        )
    with col3:
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        total_charges = st.number_input(
            "Total charges ($) — leave 0 to auto-fill as tenure × monthly",
            min_value=0.0,
            value=0.0,
            step=0.05,
        )

    st.subheader("Services")
    col1, col2, col3 = st.columns(3)
    with col1:
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    with col2:
        online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox(
            "Device protection", ["No", "Yes", "No internet service"]
        )
    with col3:
        tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox(
            "Streaming movies", ["No", "Yes", "No internet service"]
        )

    st.subheader("Demographics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with col2:
        senior_citizen = st.selectbox("Senior citizen", ["No", "Yes"])
    with col3:
        partner = st.selectbox("Partner", ["No", "Yes"])
    with col4:
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    submitted = st.form_submit_button("Predict churn probability", type="primary")

if submitted:
    if total_charges == 0.0:
        total_charges = round(tenure * monthly_charges, 2)

    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    probability = predict_churn_probability(pipeline, customer)

    st.divider()
    if probability >= 0.6:
        band, icon = "High risk", "🔴"
    elif probability >= 0.3:
        band, icon = "Medium risk", "🟡"
    else:
        band, icon = "Low risk", "🟢"

    col1, col2 = st.columns([1, 2])
    col1.metric("Churn probability", f"{probability:.1%}")
    col2.markdown(f"### {icon} {band}")
    st.progress(min(probability, 1.0))
    st.caption(
        f"Assumed total charges: ${total_charges:,.2f}. "
        "Risk bands: low < 30%, medium 30–60%, high ≥ 60%."
    )
