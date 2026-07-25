import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================
# Load CSV
# ==========================

df = pd.read_csv("data/weather_data.csv")

print("CSV Loaded Successfully")
print(df.head())

# ==========================
# Convert Timestamp
# ==========================

try:
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="%H:%M:%S")
except:
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# ==========================
# Sort Data
# ==========================

df = df.sort_values("Timestamp")
df = df.reset_index(drop=True)

# ==========================
# Remove Outliers
# ==========================

df = df[
    (df["Temperature_C"] >= 10) &
    (df["Temperature_C"] <= 50)
]

df.reset_index(drop=True, inplace=True)

print("\nRows after cleaning:", len(df))

# ==========================
# Create Lag Features
# ==========================

LAG = 10

for i in range(1, LAG + 1):
    df[f"lag_{i}"] = df["Temperature_C"].shift(i)

df.dropna(inplace=True)

# ==========================
# Features
# ==========================

feature_columns = [f"lag_{i}" for i in range(1, LAG + 1)]

X = df[feature_columns]

y = df["Temperature_C"]

# ==========================
# Train/Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    shuffle=False
)

# ==========================
# Train Random Forest
# ==========================

print("\nTraining AI Model...")

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    max_depth=12
)

model.fit(X_train, y_train)

print("Training Complete!")

# ==========================
# Test Accuracy
# ==========================

pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

print(f"MAE : {mae:.3f}")
print(f"R²  : {r2:.3f}")

# ==========================
# Save Model
# ==========================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/weather_model.pkl"
)

print("Model Saved Successfully")
# ==========================
# Future Prediction
# ==========================

future_steps = 24

print("\nPredicting Future Temperature...")

# Last 10 temperatures
last_values = list(df["Temperature_C"].tail(LAG))

future_predictions = []

for i in range(future_steps):

    x = np.array(last_values[-LAG:]).reshape(1, -1)

    prediction = model.predict(x)[0]

    future_predictions.append(prediction)

    last_values.append(prediction)

print("Prediction Completed!")

# ==========================
# Future Time
# ==========================

last_time = df["Timestamp"].iloc[-1]

future_times = pd.date_range(
    start=last_time,
    periods=future_steps + 1,
    freq="5s"
)[1:]

forecast_df = pd.DataFrame({
    "Timestamp": future_times,
    "Predicted_Temperature": future_predictions
})

print("\nForecast")

print(forecast_df)

# ==========================
# Save Forecast CSV
# ==========================

forecast_df.to_csv(
    "data/future_forecast.csv",
    index=False
)

print("\nFuture Forecast Saved")

# ==========================
# Create Graph Folder
# ==========================

os.makedirs(
    "graphs",
    exist_ok=True
)

# ==========================
# Plot
# ==========================

plt.figure(figsize=(15,7))

plt.plot(
    df["Timestamp"],
    df["Temperature_C"],
    color="blue",
    linewidth=2.5,
    label="Historical Temperature"
)

plt.plot(
    forecast_df["Timestamp"],
    forecast_df["Predicted_Temperature"],
    color="red",
    linewidth=2.5,
    linestyle="--",
    marker="o",
    markersize=4,
    label="Forecast Temperature"
)

plt.title(
    "AI Weather Forecast using Random Forest",
    fontsize=18,
    fontweight="bold"
)

plt.xlabel("Time", fontsize=12)

plt.ylabel("Temperature (°C)", fontsize=12)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    "graphs/forecast.png",
    dpi=300
)

print("\nGraph Saved Successfully")

plt.show()

print("\n========== PROJECT COMPLETED ==========")