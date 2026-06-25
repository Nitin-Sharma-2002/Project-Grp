import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# Page settings
st.set_page_config(
    page_title="Cab Fare Prediction",
    page_icon="🚕",
    layout="centered"
)

# Load model and encoders
model = joblib.load("cab_fare_model.pkl")
features = joblib.load("model_features.pkl")

cab_encoder = joblib.load("cab_encoder.pkl")
source_encoder = joblib.load("source_encoder.pkl")
destination_encoder = joblib.load("destination_encoder.pkl")
name_encoder = joblib.load("name_encoder.pkl")

st.title("🚕 Cab Fare Prediction")
st.write("Enter ride details to predict the estimated cab fare.")

# Input fields
distance = st.number_input(
    "Distance (miles)",
    min_value=0.1,
    max_value=100.0,
    value=5.0,
    step=0.1
)

cab_type = st.selectbox(
    "Cab Type",
    cab_encoder.classes_
)

source = st.selectbox(
    "Pickup Location",
    source_encoder.classes_
)

destination = st.selectbox(
    "Drop Location",
    destination_encoder.classes_
)

ride_name = st.selectbox(
    "Ride Name",
    name_encoder.classes_
)

surge_multiplier = st.number_input(
    "Surge Multiplier",
    min_value=1.0,
    max_value=5.0,
    value=1.0,
    step=0.1
)

ride_date = st.date_input(
    "Ride Date",
    value=datetime.now()
)

ride_time = st.time_input(
    "Ride Time",
    value=datetime.now().time()
)

if st.button("Predict Fare"):
    
    # Encode user text input
    cab_type_encoded = cab_encoder.transform([cab_type])[0]
    source_encoded = source_encoder.transform([source])[0]
    destination_encoded = destination_encoder.transform([destination])[0]
    name_encoded = name_encoder.transform([ride_name])[0]

    # Create input in same order as model features
    input_data = pd.DataFrame([[
        distance,
        cab_type_encoded,
        destination_encoded,
        source_encoded,
        surge_multiplier,
        name_encoded,
        ride_time.hour,
        ride_date.day,
        ride_date.month
    ]], columns=features)

    prediction = model.predict(input_data)[0]
    st.write(input_data)
    st.success(f"Estimated Cab Fare: ${prediction:.2f}")

    st.info(
        "This is an estimated fare based on the training dataset. "
        "Actual fare may change due to traffic, demand, route, and surge pricing."
    )