import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Weather Forecast AI",
    layout="wide"
)

st.title("🌦️ AI Weather Forecast Dashboard")

# --------------------------
# Load Data
# --------------------------

df = pd.read_csv("data/weather_data.csv")

forecast = pd.read_csv("data/future_forecast.csv")

model = joblib.load("models/weather_model.pkl")

# --------------------------
# Current Temperature
# --------------------------

current_temp = df["Temperature_C"].iloc[-1]

st.metric(
    "Current Temperature",
    f"{current_temp:.2f} °C"
)

# --------------------------
# Historical Data
# --------------------------

st.subheader("Historical Temperature")

st.line_chart(df["Temperature_C"])

# --------------------------
# Forecast Data
# --------------------------

st.subheader("Future Forecast")

st.dataframe(forecast)

# --------------------------
# Forecast Graph
# --------------------------

st.subheader("Forecast Graph")

st.image(
    "graphs/forecast.png",
    use_container_width=True
)

# --------------------------
# Statistics
# --------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Minimum",
    f"{df['Temperature_C'].min():.2f} °C"
)

col2.metric(
    "Maximum",
    f"{df['Temperature_C'].max():.2f} °C"
)

col3.metric(
    "Average",
    f"{df['Temperature_C'].mean():.2f} °C"
)

# --------------------------
# Last Readings
# --------------------------

st.subheader("Latest Sensor Readings")

st.dataframe(df.tail(20))

st.success("AI Forecast Generated Successfully ✅")