import streamlit as st
import numpy as np
import os
import joblib
from tensorflow.keras.models import load_model

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="Salary Prediction App",
    page_icon="💼",
    layout="centered"
)

# -------------------- LOAD MODEL & SCALERS --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = load_model(os.path.join(BASE_DIR, "salary_model.keras"), compile=False)
X_scaler = joblib.load(os.path.join(BASE_DIR, "x_scaler.pkl"))
Y_scaler = joblib.load(os.path.join(BASE_DIR, "y_scaler.pkl"))

# -------------------- SIDEBAR --------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "📊 Predict Salary", "📈 Insights", "ℹ️ About"]
)

# -------------------- HOME --------------------
if page == "🏠 Home":
    st.markdown("<h1 style='text-align:center;'>💼 Salary Prediction App</h1>", unsafe_allow_html=True)
    st.markdown("""
    ### 👋 Welcome!
    Predict salary based on **years of experience** using Machine Learning.
    👉 Use the **sidebar** to navigate.
    """)

# -------------------- PREDICTION --------------------
elif page == "📊 Predict Salary":
    st.header("📊 Salary Prediction")

    with st.form("prediction_form"):
        years_exp = st.slider("Select Years of Experience", 0, 20, 2)
        submit = st.form_submit_button("Predict Salary 💰")

    if submit:
        input_scaled = X_scaler.transform([[years_exp]])
        pred_scaled = model.predict(input_scaled)
        salary = Y_scaler.inverse_transform(pred_scaled)

        st.success(f"💰 Predicted Salary: ₹ {salary[0][0]:,.2f}")

# -------------------- INSIGHTS --------------------
elif page == "📈 Insights":
    st.header("📈 Salary Growth Insights")

    exp_range = np.arange(0, 21).reshape(-1, 1)
    exp_scaled = X_scaler.transform(exp_range)
    salaries = Y_scaler.inverse_transform(model.predict(exp_scaled))

    st.line_chart(salaries.flatten())
    st.caption("📌 Predicted salary trend based on experience")

# -------------------- ABOUT --------------------
elif page == "ℹ️ About":
    st.header("ℹ️ About This Project")
    st.markdown("""
    **ML Model:** Linear Regression using Neural Network  
    **Tech:** Python, Streamlit, TensorFlow, Scikit-learn  
    **Developed by:** POORNI 👩‍💻
    """)

st.markdown("---")
st.caption("© 2025 Salary Prediction App | Built with ❤️ using Streamlit")
