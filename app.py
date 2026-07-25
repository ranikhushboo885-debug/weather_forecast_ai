import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Weather Forecast AI",
    layout="wide"
)

st.title("🌦️ AI Weather Forecast Dashboard")

# --------------------------
# Load Data & Model
# --------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/weather_data.csv")
    return df

@st.cache_resource
def load_model():
    return joblib.load("models/weather_model.pkl")

try:
    df = load_data()
    model = load_model()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# --------------------------
# Current Temperature & Stats
# --------------------------
current_temp = df["Temperature_C"].iloc[-1]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Current Temp", f"{current_temp:.2f} °C")
col2.metric("Minimum Temp", f"{df['Temperature_C'].min():.2f} °C")
col3.metric("Maximum Temp", f"{df['Temperature_C'].max():.2f} °C")
col4.metric("Average Temp", f"{df['Temperature_C'].mean():.2f} °C")

st.markdown("---")

# --------------------------
# Dynamic AI Prediction Section
# --------------------------
st.subheader("🤖 Live AI Weather Prediction")

tab1, tab2 = st.tabs(["Custom Input Prediction", "Auto N-Day Forecast"])

# TAB 1: Single Custom Prediction via Sidebar or Input Boxes
with tab1:
    st.markdown("##### Predict temperature based on custom inputs")
    
    # Example features (Adjust feature names according to your ML model)
    c1, c2, c3 = st.columns(3)
    with c1:
        humidity = st.slider("Humidity (%)", 0, 100, 60)
    with c2:
        pressure = st.number_input("Pressure (hPa)", value=1013.25)
    with c3:
        wind_speed = st.number_input("Wind Speed (km/h)", value=12.0)

    if st.button("Predict Temperature", type="primary"):
        # Put your model's exact input features array here
        # Example: model.predict([[humidity, pressure, wind_speed]])
        input_data = np.array([[humidity, pressure, wind_speed]])
        
        try:
            predicted_temp = model.predict(input_data)[0]
            st.success(f"🌡️ Predicted Temperature: **{predicted_temp:.2f} °C**")
        except Exception as err:
            st.error(f"Prediction Error: Make sure input shape matches your trained model. ({err})")

# TAB 2: Dynamic Multi-Day Future Forecast Generation
with tab2:
    st.markdown("##### Generate Future Forecast Graph")
    days_to_predict = st.slider("Select Days to Forecast", min_value=1, max_value=14, value=7)
    
    if st.button("Generate Forecast Graph"):
        # Generating dummy future predictions (Replace logic with actual recursive model predictions)
        last_temps = df["Temperature_C"].tail(10).values
        future_preds = []
        
        # Example recursive prediction simulation
        curr = last_temps[-1]
        for _ in range(days_to_predict):
            # If your model accepts last temperature to predict next:
            # curr = model.predict([[curr]])[0]
            curr += np.random.uniform(-1.5, 1.5) # Placeholder simulation
            future_preds.append(curr)

        # Create Forecast DataFrame
        future_dates = pd.date_range(start=pd.Timestamp.now(), periods=days_to_predict, freq='D')
        forecast_df = pd.DataFrame({'Date': future_dates, 'Predicted_Temp_C': future_preds})
        
        # Display Table and Chart
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.dataframe(forecast_df, use_container_width=True)
            
        with col_b:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(forecast_df['Date'], forecast_df['Predicted_Temp_C'], marker='o', color='orange', label='Forecast')
            ax.set_ylabel("Temperature (°C)")
            ax.set_title(f"{days_to_predict}-Day Future Forecast")
            ax.grid(True)
            plt.xticks(rotation=45)
            st.pyplot(fig)

st.markdown("---")

# --------------------------
# Historical Data & Logs
# --------------------------
st.subheader("📈 Historical Data")
st.line_chart(df["Temperature_C"])

with st.expander("View Raw Sensor Data"):
    st.dataframe(df.tail(20), use_container_width=True)