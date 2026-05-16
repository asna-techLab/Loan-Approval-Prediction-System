import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="Loan Approval Prediction", layout="wide")

st.title("🏦 Loan Approval Prediction App")
st.write("This app predicts whether a loan will be Approved or Rejected using Machine Learning.")

# ----------------------------
# LOAD DATASET
# ----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("loan_data.csv")  # change name if different
    return df

df = load_data()

st.subheader("📌 Dataset Preview")
st.dataframe(df.head())

# ----------------------------
# DATA PREPROCESSING
# ----------------------------
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

cat_features = X.select_dtypes(include=["object"]).columns
num_features = X.select_dtypes(exclude=["object"]).columns

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_features),
        ("cat", categorical_transformer, cat_features)
    ]
)

# ----------------------------
# TRAIN MODEL
# ----------------------------
model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model.fit(X_train, y_train)

# ----------------------------
# MODEL ACCURACY
# ----------------------------
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

st.subheader("📊 Model Accuracy")
st.success(f"Random Forest Accuracy: {acc*100:.2f}%")

# ----------------------------
# USER INPUT FORM
# ----------------------------
st.subheader("📝 Enter Applicant Details")

user_input = {}

col1, col2 = st.columns(2)

for i, col in enumerate(X.columns):
    if col in cat_features:
        values = df[col].unique().tolist()
        if i % 2 == 0:
            user_input[col] = col1.selectbox(col, values)
        else:
            user_input[col] = col2.selectbox(col, values)
    else:
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        mean_val = float(df[col].mean())

        if i % 2 == 0:
            user_input[col] = col1.number_input(col, min_value=min_val, max_value=max_val, value=mean_val)
        else:
            user_input[col] = col2.number_input(col, min_value=min_val, max_value=max_val, value=mean_val)

input_df = pd.DataFrame([user_input])

# ----------------------------
# PREDICTION BUTTON
# ----------------------------
if st.button("🔍 Predict Loan Status"):
    prediction = model.predict(input_df)[0]

    if prediction == 1 or prediction == "Approved":
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")