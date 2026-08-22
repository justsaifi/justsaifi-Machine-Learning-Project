import streamlit as st
import joblib
import pandas as pd


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Credit Default Risk",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("models/credit_default_model.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")
threshold = joblib.load("models/threshold.pkl")


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(135deg, #172554, #2563eb);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe;
    font-size: 17px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 10px;
}

.result-card {
    padding: 25px;
    border-radius: 16px;
    margin-top: 20px;
    text-align: center;
}

.result-card h2 {
    margin-bottom: 5px;
}

.probability {
    font-size: 38px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #6b7280;
    margin-top: 40px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="hero">

<h1>💳 Credit Default Risk Predictor</h1>

<p>
Estimate whether a credit card customer is likely to
default on their payment next month.
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# CUSTOMER INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">👤 Customer Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

with col2:

    gender_label = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col3:

    marriage_label = st.selectbox(
        "Marital Status",
        ["Married", "Single", "Other"]
    )


# Convert labels to dataset codes

sex = {
    "Male": 1,
    "Female": 2
}[gender_label]

marriage = {
    "Married": 1,
    "Single": 2,
    "Other": 3
}[marriage_label]


# =========================================================
# EDUCATION + CREDIT LIMIT
# =========================================================

st.markdown(
    '<div class="section-title">🎓 Financial Profile</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    education_label = st.selectbox(
        "Education Level",
        [
            "Graduate School",
            "University",
            "High School",
            "Other"
        ]
    )

with col2:

    limit_bal = st.number_input(
        "Credit Limit",
        min_value=10000,
        max_value=1000000,
        value=100000,
        step=10000
    )


education = {
    "Graduate School": 1,
    "University": 2,
    "High School": 3,
    "Other": 4
}[education_label]


# =========================================================
# PAYMENT BEHAVIOR
# =========================================================

st.markdown(
    '<div class="section-title">📅 Payment Behaviour</div>',
    unsafe_allow_html=True
)

st.caption(
    "Tell us how the customer has been managing recent credit card payments."
)


payment_options = {
    "Paid on time": 0,
    "1 month late": 1,
    "2 months late": 2,
    "3 months late": 3,
    "4 months late": 4,
    "5 months late": 5,
    "6 months late": 6,
    "7 months late": 7,
    "8 months late": 8
}


col1, col2 = st.columns(2)

with col1:

    pay_0_label = st.selectbox(
        "Current Payment Status",
        list(payment_options.keys())
    )

with col2:

    pay_2_label = st.selectbox(
        "Previous Payment Status",
        list(payment_options.keys())
    )


pay_0 = payment_options[pay_0_label]
pay_2 = payment_options[pay_2_label]


# =========================================================
# RECENT BILL & PAYMENT
# =========================================================

st.markdown(
    '<div class="section-title">💰 Recent Account Activity</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    bill_amt1 = st.number_input(
        "Latest Bill Amount",
        min_value=0,
        value=50000,
        step=1000
    )

with col2:

    pay_amt1 = st.number_input(
        "Latest Payment Amount",
        min_value=0,
        value=5000,
        step=1000
    )


# =========================================================
# PREDICTION BUTTON
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

predict_button = st.button(
    "🔮  Predict Default Risk",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    # -----------------------------------------------------
    # Remaining features
    # -----------------------------------------------------
    # These features are required by the trained model.
    # Since the simplified UI does not ask the user for
    # every historical month, reasonable placeholder
    # values are used for the remaining fields.
    # -----------------------------------------------------

    input_data = pd.DataFrame([{

        "LIMIT_BAL": limit_bal,

        "SEX": sex,

        "EDUCATION": education,

        "MARRIAGE": marriage,

        "AGE": age,

        "PAY_0": pay_0,

        "PAY_2": pay_2,

        "PAY_3": 0,

        "PAY_4": 0,

        "PAY_5": 0,

        "PAY_6": 0,

        "BILL_AMT1": bill_amt1,

        "BILL_AMT2": bill_amt1,

        "BILL_AMT3": bill_amt1,

        "BILL_AMT4": bill_amt1,

        "BILL_AMT5": bill_amt1,

        "BILL_AMT6": bill_amt1,

        "PAY_AMT1": pay_amt1,

        "PAY_AMT2": pay_amt1,

        "PAY_AMT3": pay_amt1,

        "PAY_AMT4": pay_amt1,

        "PAY_AMT5": pay_amt1,

        "PAY_AMT6": pay_amt1
    }])


    # -----------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------

    processed_data = preprocessor.transform(input_data)


    # -----------------------------------------------------
    # Prediction probability
    # -----------------------------------------------------

    probability = float(model.predict_proba(processed_data)[0][1])

    prediction = int(probability >= threshold)

    probability_percent = probability * 100


    # =====================================================
    # RESULT
    # =====================================================

    st.markdown(
        '<div class="section-title">📊 Prediction Result</div>',
        unsafe_allow_html=True
    )


    if prediction == 1:

        st.error(
            f"""
            ### 🔴 Higher Risk of Default

            **Estimated Default Probability: {probability_percent:.1f}%**

            The model estimates that this customer has a higher
            likelihood of defaulting on next month's payment.
            """
        )

    else:

        st.success(
            f"""
            ### 🟢 Lower Risk of Default

            **Estimated Default Probability: {probability_percent:.1f}%**

            The model estimates that this customer is less likely
            to default on next month's payment.
            """
        )


    # -----------------------------------------------------
    # Probability bar
    # -----------------------------------------------------

    st.progress(
        min(probability, 1.0),
        text=f"Default probability: {probability_percent:.1f}%"
    )


    st.caption(
        f"Model decision threshold: {threshold:.2f}"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

Credit Card Default Prediction • Machine Learning Project

</div>
""", unsafe_allow_html=True)
