#when -1 strong negative correlation
#when 1 strong positive correlation
#gender 1 female 0 male
#churn 1 yes 0 no
#scaler is exported as scaler.pkl
#model is exported as model.pkl
#order of the x is 'Age', 'Gender', 'Tenure', 'MonthlyCharges'


import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import pandas as pd

# Load assets
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")
df = pd.read_csv("customer_churn_data.csv")  # Make sure 'Churn' column exists

# Set up page
st.set_page_config(page_title="Customer Churn", layout="wide")
st.title("Customer Churn Prediction & Dashboard")

# Sidebar
menu = st.sidebar.radio("Select View", ["🔮 Predict Churn", "📊 Dashboard Insights"])

# 1️⃣ Prediction Section
if menu == "🔮 Predict Churn":
    st.header("🔮 Predict if a customer will churn")

    st.write("Please enter the values and hit the predict button to get a prediction.")
    st.divider()

    # Input fields
    age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)
    tenure = st.number_input("Enter Tenure (months)", min_value=0, max_value=130, value=10)
    monthlycharge = st.number_input("Enter Monthly Charges", min_value=30, max_value=150)
    gender = st.selectbox("Enter Gender", ["Male", "Female"])
    
    st.divider()

    # Predict button
    predictbutton = st.button("Predict")

    if predictbutton:
        gender_selected = 1 if gender == "Female" else 0
        

        X= pd.DataFrame([[age, gender_selected, tenure, monthlycharge]],
                        columns=['Age','Gender','MonthlyCharges','Tenure'])

        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        prediction = model.predict(t5777777)[0]
        predicted = "Churn" if prediction == 1 else "Not Churn"
        st.success(f"🎯 Prediction: {predicted}")
    else:
        st.info("Please enter the values and press the Predict button.")

# 2️⃣ Dashboard Insights Section
elif menu == "📊 Dashboard Insights":
    st.header("📊 Customer Churn Insights")
    
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.markdown("### 🔹 Churn Breakdown")
    churn_counts = df['Churn'].value_counts()
    fig1 = px.pie(names=churn_counts.index, values=churn_counts.values, title='Churn vs No Churn')
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("### 🔹 Monthly Charges Distribution")
    fig2 = px.histogram(df, x='MonthlyCharges', color='Churn', barmode='overlay')
    st.plotly_chart(fig2, use_container_width=True)

    if 'Contract' in df.columns:
        st.markdown("### 🔹 Churn by Contract Type")
        fig3 = px.histogram(df, x='Contract', color='Churn', barmode='group')
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("### 🔹 Overall Churn Rate")
    churn_rate = df['Churn'].mean()
    st.metric("Churn Rate", f"{churn_rate:.2%}")
    