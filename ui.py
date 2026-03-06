import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.title("California House Price Estimator")
st.markdown("Fill in the details...")

col1, col2 = st.columns(2)

with col1:
    longitude = st.number_input("Longitude", value=-122.23)
    latitude = st.number_input("Latitude", value=37.88)
    housing_median_age = st.number_input("Median Age of Housing", value=41)
    total_rooms = st.number_input("Total Rooms", value=880)
    total_bedrooms = st.number_input("Total Bedrooms", value=129)

with col2:
    population = st.number_input("Population", value=322)
    households = st.number_input("Households", value=126)
    median_income = st.number_input("Median Income", value=8.32)
    ocean_proximity = st.selectbox("Ocean Proximity", options=["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"])

if st.button("Predict Price"):
    payload = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity
    }

    response = requests.post(API_URL, json=payload)

    if response.status_code == 200:
        price = response.json().get("predicted_price")
        st.success(f"Estimated House Price: ${price:,.0f}")
    else:
        st.error("Something went wrong. Check your API")