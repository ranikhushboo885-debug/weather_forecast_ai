import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(
    page_title="AI Weather Forecast Dashboard",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ Real-time AI Weather Prediction Dashboard")

# --------------------------
# 1. Load Data & ML Model
# --------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/weather_data.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/weather_model.pkl")

try:
    df = load_data()
    model = load_model()
except Exception as e:
    st.error(f"❌ Error loading files: {e}")
    st.stop()

# Select numeric columns from CSV
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if len(numeric_cols) == 0:
    st.error("CSV file me koi numeric columns nahi mile!")
    st.stop()

# --------------------------
# 2. Helper Function for Prediction
# --------------------------
def get_prediction_input(df_data, model_features_count=10):
    # Take latest values from numeric columns
    latest_values = df_data[numeric_cols].iloc[-1].values
    
    # Adjust vector length to match exactly 10 features expected by RandomForest
    if len(latest_values) < model_features_count:
        # Repeat values if less than 10
        input_vec = np.pad(latest_values, (0, model_features_count - len(latest_values)), mode='edge')
    else:
        input_vec = latest_values[:model_features_count]
        
    return input_vec.reshape(1, -1)

# --------------------------
# 3. Top Stats
# --------------------------
current_temp = float(df["Temperature_C"].iloc[-1]) if "Temperature_C" in df.columns else float(df[numeric_cols[0]].iloc[-1])

c1, c2, c3 = st.columns(3)
c1.metric("Current Temp", f"{current_temp:.2f} °C")
c2.metric("Min Temp", f"{df['Temperature_C'].min():.2f} °C" if "Temperature_C" in df.columns else "N/A")
c3.metric("Max Temp", f"{df['Temperature_C'].max():.2f} °C" if "Temperature_C" in df.columns else "N/A")

st.markdown("---")

# --------------------------
# 4. Predictions Section
# --------------------------
st.subheader("🔮 AI Weather Predictions")

tab1, tab2 = st.tabs(["⏰ Hourly Prediction", "📅 Daily Forecast"])

# TAB 1: Hourly Predictions
with tab1:
    st.markdown("##### ⏱️ Kitne ghnte baad ka weather predict karna hai?")
    hours = st.slider("Select Hours Ahead", min_value=1, max_value=24, value=5)
    
    if st.button("Predict Hourly Weather", type="primary"):
        future_hourly_preds = []
        timestamps = []
        now = datetime.now()
        
        # Prepare 10-feature input array
        input_data = get_prediction_input(df, 10)
        
        for i in range(1, hours + 1):
            next_time = now + timedelta(hours=i)
            
            # Model Predicts with 10 features
            pred = model.predict(input_data)[0]
            future_hourly_preds.append(pred)
            timestamps.append(next_time.strftime("%I:%M %p"))
            
            # Update input vector dynamically for the next hour
            input_data[0][0] = pred

        st.success(f"🌡️ **Predicted Temperature after {hours} Hours ({timestamps[-1]}):** `{future_hourly_preds[-1]:.2f} °C`")
        
        # Plot Graph
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(timestamps, future_hourly_preds, marker='o', color='#007ACC', linewidth=2)
        ax.set_ylabel("Temperature (°C)")
        ax.set_title(f"Next {hours} Hours Weather Trend")
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.xticks(rotation=45)
        st.pyplot(fig)

# TAB 2: Daily Predictions
with tab2:
    st.markdown("##### 📅 Agle kitne dino (Days) ka forecast chahiye?")
    days = st.slider("Select Days Ahead", min_value=1, max_value=10, value=5)
    
    if st.button("Predict Future Days Weather", type="primary"):
        daily_preds = []
        day_labels = []
        today = datetime.now()
        
        input_data = get_prediction_input(df, 10)
        
        for i in range(1, days + 1):
            next_day = today + timedelta(days=i)
            
            pred = model.predict(input_data)[0]
            daily_preds.append(pred)
            day_labels.append(next_day.strftime("%a, %b %d"))
            
            # Update input for next day prediction step
            input_data[0][0] = pred

        forecast_df = pd.DataFrame({
            "Day / Date": day_labels,
            "Predicted_Temp (°C)": np.round(daily_preds, 2)
        })

        col_a, col_b = st.columns([1, 2])
        
        with col_a:
            st.markdown(f"##### 📊 Predictions Table")
            st.dataframe(forecast_df, use_container_width=True)
            st.info(f"👉 **Kal (Tomorrow) ka Predicted Temp:** `{daily_preds[0]:.2f} °C`")

        with col_b:
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            ax2.plot(forecast_df["Day / Date"], forecast_df["Predicted_Temp (°C)"], marker='s', color='#FF5722', linewidth=2)
            ax2.set_ylabel("Temperature (°C)")
            ax2.set_title(f"Next {days} Days Temperature Forecast")
            ax2.grid(True, linestyle="--", alpha=0.5)
            plt.xticks(rotation=30)
            st.pyplot(fig2)

st.markdown("---")

# --------------------------
# 5. Past Historical Graph
# --------------------------
st.subheader("📈 Past Historical Temperature Graph")
if "Temperature_C" in df.columns:
    st.line_chart(df["Temperature_C"])