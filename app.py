import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("stress_model.pkl")

# Load dataset
data = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

st.title("Personalized AI Wellbeing Monitoring System")

# Select person
user = st.selectbox("Select Person", data["Person ID"].unique())

# Filter user data
user_data = data[data["Person ID"] == user]

# -------- USER INFORMATION --------
st.subheader("User Information")

st.write("Age:", user_data["Age"].iloc[0])
st.write("Gender:", user_data["Gender"].iloc[0])
st.write("Occupation:", user_data["Occupation"].iloc[0])
st.write("BMI Category:", user_data["BMI Category"].iloc[0])

# -------- PERSONAL BASELINE --------
sleep_base = user_data["Sleep Duration"].mean()
activity_base = user_data["Physical Activity Level"].mean()
hr_base = user_data["Heart Rate"].mean()

st.subheader("Personal Baseline")

st.write("Sleep Baseline:", round(sleep_base,2))
st.write("Activity Baseline:", round(activity_base,2))
st.write("Heart Rate Baseline:", round(hr_base,2))

# -------- CURRENT INPUT --------
st.subheader("Enter Current Lifestyle Data")

sleep = st.slider("Sleep Duration",0.0,12.0,7.0)
activity = st.slider("Physical Activity Level",0.0,100.0,50.0)
heart_rate = st.slider("Heart Rate",40,120,70)

# Calculate deviation from baseline
sleep_dev = sleep - sleep_base
activity_dev = activity - activity_base
hr_dev = heart_rate - hr_base

# -------- PREDICTION --------
if st.button("Predict Stress"):

    features = np.array([[sleep_dev,activity_dev,hr_dev]])

    prediction = model.predict(features)

    if prediction[0] == 0:
        st.success("Low Stress")
        stress_score = 20

    elif prediction[0] == 1:
        st.warning("Moderate Stress")
        stress_score = 50

    else:
        st.error("High Stress")
        stress_score = 80

    # -------- WELLBEING SCORE --------
    wellbeing = 100 - stress_score

    st.subheader("Wellbeing Score")
    st.write(f"{wellbeing} / 100")

    st.progress(wellbeing / 100)

    # -------- ACTUAL STRESS --------
    actual_stress = user_data["Stress Level"].iloc[0]

    st.subheader("Actual Stress Level (Dataset)")
    st.write(actual_stress)

    # -------- BASELINE VS CURRENT GRAPH --------
    st.subheader("Lifestyle vs Personal Baseline")

    fig, ax = plt.subplots()

    labels = ["Sleep", "Activity", "Heart Rate"]

    baseline_values = [sleep_base, activity_base, hr_base]
    current_values = [sleep, activity, heart_rate]

    x = np.arange(len(labels))

    ax.bar(x - 0.2, baseline_values, 0.4, label="Baseline")
    ax.bar(x + 0.2, current_values, 0.4, label="Current")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel("Values")
    ax.set_title("Current Lifestyle vs Personal Baseline")

    ax.legend()

    st.pyplot(fig)

    # -------- HEALTH STATUS --------
    st.subheader("Health Status")

    if wellbeing < 40:
        st.error("High stress risk. Immediate lifestyle adjustment recommended.")

    elif wellbeing < 70:
        st.warning("Moderate wellbeing. Improve sleep and physical activity.")

    else:
        st.success("Good wellbeing status.")

    # -------- AI RECOMMENDATIONS --------
    st.subheader("AI Recommendations")

    if sleep < 6:
        st.write("Increase sleep duration to improve recovery.")

    if activity < 40:
        st.write("Increase physical activity for better health.")

    if heart_rate > 90:
        st.write("Heart rate is high. Consider relaxation techniques.")

    if sleep >=7 and activity >=50 and heart_rate <80:
        st.write("Your lifestyle indicators look balanced. Keep it up!")
