import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Churn Predictor")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stTitle { color: #1e3d59; font-family: 'Helvetica Neue', sans-serif; }
    </style>
    """, unsafe_allow_html=True)

MODEL_PATH = "churn_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(f"Error: {MODEL_PATH} not found. Please run 'train_model.py' first!")
else:
    model = joblib.load(MODEL_PATH)

    st.title("Customer Churn Prediction App")
    st.write("Enter customer details below to predict the likelihood of churning.")

    with st.container():
        col1, col2 = st.columns(2)
        
        with col1:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=600.0)
        
        with col2:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

    st.markdown("---")

    if st.button("Predict Customer Status"):
        input_data = {
            'tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges],
            'Contract': [contract],
            'InternetService': [internet_service]
        }
        input_df = pd.DataFrame(input_data)
        
        pred = model.predict(input_df)[0]
        prob_churn = model.predict_proba(input_df)[0][1]
        prob_stay = 1 - prob_churn
        
        if pred == 1:
            st.error(f"Result: Customer will Churn")
            st.write(f"Probability of Churn: {prob_churn:.2%}")
        else:
            st.success(f"Result: Customer will Stay")
            st.write(f"Probability of Staying: {prob_stay:.2%}")
        
        st.info("Insights: Higher monthly charges and month-to-month contracts are common indicators of churn.")
