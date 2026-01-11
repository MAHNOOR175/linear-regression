import streamlit as st
import numpy as np
import joblib

# Load saved models
model = joblib.load("linear_regression_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca_95.pkl")

st.title("California Housing Price Prediction")

st.write("Enter the housing feature values to predict the median house value.")

# Input fields for 8 features
MedInc = st.number_input("Median Income", min_value=0.0)
HouseAge = st.number_input("House Age", min_value=0.0)
AveRooms = st.number_input("Average Rooms", min_value=0.0)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.0)
Population = st.number_input("Population", min_value=0.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.0)
Latitude = st.number_input("Latitude", min_value=0.0)
Longitude = st.number_input("Longitude", min_value=0.0)

# Predict button
if st.button("Predict Median House Value"):
    # Combine inputs into array
    input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                             Population, AveOccup, Latitude, Longitude]])
    
    # Scale → PCA → Predict
    input_scaled = scaler.transform(input_data)
    input_pca = pca.transform(input_scaled)
    prediction = model.predict(input_pca)

    st.success(f"Predicted Median House Value: ${prediction[0]:.2f}")
