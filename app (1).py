import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Insurance Charges Predictor", page_icon="💰")
st.title("Insurance Charges Prediction")
st.write("Enter the details below to estimate insurance charges.")

@st.cache_resource
def load_model():
    with open("linear_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

with st.form("prediction_form"):
    age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
    sex = st.selectbox("Sex", ["female", "male"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0, step=0.1)
    children = st.number_input("Number of Children", min_value=0, max_value=10, value=0, step=1)
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
    submitted = st.form_submit_button("Predict Insurance Charges")

if submitted:
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Insurance Charges: ${prediction:,.2f}")
    st.caption("This is a model estimate, not an insurance quote.")
