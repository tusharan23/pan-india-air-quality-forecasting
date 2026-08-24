import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -----------------------------
# Load model
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "outputs" / "xgboost_pm25_model.pkl")

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="PM2.5 Air Quality Forecast",
    page_icon="🌫️",
    layout="wide"
)

st.title("🌫️ Pan-India PM2.5 Air Quality Forecasting")
st.write(
    "Machine learning-based PM2.5 prediction using pollutant, "
    "temporal, and historical air-quality features."
)

# -----------------------------
# Model performance
# -----------------------------
st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MAE", "9.22 µg/m³")

with col2:
    st.metric("RMSE", "14.92 µg/m³")

with col3:
    st.metric("R² Score", "0.858")

st.caption("Final model: XGBoost")

# -----------------------------
# Input section
# -----------------------------
st.subheader("Enter Air Quality Information")

col1, col2, col3 = st.columns(3)

with col1:
    pm10 = st.number_input("PM10", min_value=0.0, value=100.0)
    no = st.number_input("NO", min_value=0.0, value=20.0)
    no2 = st.number_input("NO2", min_value=0.0, value=20.0)
    nox = st.number_input("NOx", min_value=0.0, value=30.0)

with col2:
    nh3 = st.number_input("NH3", min_value=0.0, value=20.0)
    co = st.number_input("CO", min_value=0.0, value=1.0)
    so2 = st.number_input("SO2", min_value=0.0, value=20.0)
    o3 = st.number_input("O3", min_value=0.0, value=30.0)

with col3:
    benzene = st.number_input("Benzene", min_value=0.0, value=2.0)
    toluene = st.number_input("Toluene", min_value=0.0, value=5.0)
    xylene = st.number_input("Xylene", min_value=0.0, value=2.0)

# -----------------------------
# Date features
# -----------------------------
st.subheader("Forecast Date")

col1, col2, col3, col4 = st.columns(4)

with col1:
    year = st.number_input(
        "Year",
        min_value=2015,
        max_value=2030,
        value=2020
    )

with col2:
    month = st.number_input(
        "Month",
        min_value=1,
        max_value=12,
        value=1
    )

with col3:
    day = st.number_input(
        "Day",
        min_value=1,
        max_value=31,
        value=15
    )

with col4:
    day_of_week = st.number_input(
        "Day of Week",
        min_value=0,
        max_value=6,
        value=0,
        help="0 = Monday, 6 = Sunday"
    )

# -----------------------------
# Historical PM2.5 features
# -----------------------------
st.subheader("Historical PM2.5 Information")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    lag1 = st.number_input(
        "Lag 1 Day",
        min_value=0.0,
        value=50.0
    )

with col2:
    lag3 = st.number_input(
        "Lag 3 Days",
        min_value=0.0,
        value=50.0
    )

with col3:
    lag7 = st.number_input(
        "Lag 7 Days",
        min_value=0.0,
        value=50.0
    )

with col4:
    roll3 = st.number_input(
        "Rolling 3 Days",
        min_value=0.0,
        value=50.0
    )

with col5:
    roll7 = st.number_input(
        "Rolling 7 Days",
        min_value=0.0,
        value=50.0
    )

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict PM2.5", type="primary"):

    input_data = pd.DataFrame([{
        "PM10": pm10,
        "NO": no,
        "NO2": no2,
        "NOx": nox,
        "NH3": nh3,
        "CO": co,
        "SO2": so2,
        "O3": o3,
        "Benzene": benzene,
        "Toluene": toluene,
        "Xylene": xylene,
        "Year": year,
        "Month": month,
        "Day": day,
        "DayOfWeek": day_of_week,
        "PM2.5_lag1": lag1,
        "PM2.5_lag3": lag3,
        "PM2.5_lag7": lag7,
        "PM2.5_roll3": roll3,
        "PM2.5_roll7": roll7
    }])

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        "Predicted PM2.5",
        f"{prediction:.2f} µg/m³"
    )

    # PM2.5 interpretation
    if prediction <= 30:
        category = "Good"
    elif prediction <= 60:
        category = "Moderate"
    elif prediction <= 90:
        category = "Poor"
    elif prediction <= 120:
        category = "Very Poor"
    else:
        category = "Severe"

    st.info(f"PM2.5 Level: **{category}**")

# -----------------------------
# Project information
# -----------------------------
st.divider()

st.subheader("About the Model")

st.write(
    "The system uses XGBoost regression to forecast PM2.5 concentration "
    "from pollutant concentrations, temporal features, and historical "
    "PM2.5 lag and rolling-average features."
)