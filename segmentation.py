import streamlit as st
import pandas as pd
import joblib

kmeans = joblib.load(
    r"C:\Users\asus\Desktop\customer segmentation\kmeans_model.pkl"
)

scaler = joblib.load(
    r"C:\Users\asus\Desktop\customer segmentation\scaler.pkl"
)

import os

st.write("Current folder:", os.getcwd())
st.write("Scaler path:", os.path.abspath("scaler.pkl"))


# st.write("Scaler features:", scaler.feature_names_in_)
# st.write("KMeans features:", kmeans.n_features_in_)


st.title("Customer Segmentation App")
st.write("Enter customer details")

age = st.number_input("Age", min_value=18, max_value=100, value=35)
income = st.number_input("Income", min_value=0, max_value=200000, value=5000)
total_spending = st.number_input("Total Spending", min_value=0, max_value=5000, value=1000)
num_web_purchases = st.number_input("Number of Web Purchases", min_value=0, max_value=100, value=10)
num_store_purchases = st.number_input("Number of Store Purchases", min_value=0, max_value=100, value=10)
num_web_visits = st.number_input("Number of Web Visits per Month", min_value=0, max_value=50, value=0)
recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)


segment_names = {
    0: "Budget Customers",
    1: "Regular Customers",
    2: "Premium Customers",
    3: "High Value Customers"
}

if st.button("Predict Segment"):

    input_data = pd.DataFrame({
    "Age": [age],
    "Income": [income],
    "Total_Spending": [total_spending],
    "NumWebPurchases": [num_web_purchases],
    "NumStorePurchases": [num_store_purchases],
    "NumWebVisitsMonth": [num_web_visits],
    "Recency": [recency]
})

    input_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_scaled)[0]

    st.success(f"Predicted Segment: Cluster {cluster}")

    
    