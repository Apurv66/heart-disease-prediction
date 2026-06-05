import pandas as pd
import streamlit as st
import joblib as jb

model = jb.load('model.joblib')

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title("❤️ Heart Disease Prediction App")

st.write("Enter patient details below:")

age = st.number_input("Age", min_value=1, max_value=120, value=50)
bp = st.number_input("Blood Pressure", value=120)
cholesterol = st.number_input("Cholesterol", value=200)
max_hr = st.number_input("Max Heart Rate", value=150)
st_depression = st.number_input("ST Depression", value=1.0)

sex = st.selectbox("Sex", [0, 1])  # 0 = female, 1 = male

chest_pain_type = st.selectbox("Chest Pain Type", [1, 2, 3, 4])

fbs_over_120 = st.selectbox("Fasting Blood Sugar > 120", [0, 1])

ekg_results = st.selectbox("EKG Results", [0, 1, 2])

exercise_angina = st.selectbox("Exercise Induced Angina", [0, 1])

slope_of_st = st.selectbox("Slope of ST", [1, 2, 3])

number_of_vessels_fluro = st.selectbox("Number of Vessels (Fluro)", [0, 1, 2, 3])

thallium = st.selectbox("Thallium Test", [3, 6, 7])

if st.button("Predict"):

    input_data = pd.DataFrame([{
        'age': age,
        'bp': bp,
        'cholesterol': cholesterol,
        'max_hr': max_hr,
        'st_depression': st_depression,
        'sex': sex,
        'chest_pain_type': chest_pain_type,
        'fbs_over_120': fbs_over_120,
        'ekg_results': ekg_results,
        'exercise_angina': exercise_angina,
        'slope_of_st': slope_of_st,
        'number_of_vessels_fluro': number_of_vessels_fluro,
        'thallium': thallium
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Heart Disease\nProbability: {probability:.2f}")
    else:
        st.success(f"✅ Low Risk of Heart Disease\nProbability: {probability:.2f}")


st.write("---")
st.caption("⚠️ This is not medical advice. For educational purposes only.")