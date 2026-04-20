# Customer Churn Prediction (Lab 12 Task 5)

This repository contains a Machine Learning application built with Streamlit and Scikit-Learn to predict customer churn.

## Files
- train_model.py: Script to train the model and save churn_model.pkl.
- app.py: The Streamlit web interface.
- requirements.txt: Dependencies for deployment.
- WA_Fn-UseC_-Telco-Customer-Churn.csv: Dataset.

## Deployment to Render
1.  **GitHub**: Upload this folder to a new GitHub repository.
2.  **Render**:
    *   Create a new Web Service.
    *   Connect your GitHub repository.
    *   Environment: Python.
    *   Build Command: pip install -r requirements.txt
    *   Start Command: streamlit run app.py

## Local Usage
1.  Install dependencies: pip install -r requirements.txt
2.  Train the model: python train_model.py
3.  Run the app: streamlit run app.py
