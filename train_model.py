import pandas as pd
import joblib
import os
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

def check_data():
    if not os.path.exists(DATA_PATH):
        demo_data = {
            'tenure': np.random.randint(1, 72, 100),
            'MonthlyCharges': np.random.uniform(20, 120, 100),
            'TotalCharges': np.random.uniform(20, 8000, 100).astype(str),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], 100),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], 100),
            'Churn': np.random.choice(['Yes', 'No'], 100)
        }
        pd.DataFrame(demo_data).to_csv(DATA_PATH, index=False)

check_data()
data = pd.read_csv(DATA_PATH)

data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce').fillna(0)
data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})

num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
cat_features = ['Contract', 'InternetService']

X = data[num_features + cat_features]
y = data['Churn']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('model', LogisticRegression())
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)

joblib.dump(pipeline, "churn_model.pkl")
print("Model 'churn_model.pkl' created successfully!")
