import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# Load data
df = pd.read_csv("data/retail_data.csv", parse_dates=["date"])

# Sort data
df = df.sort_values("date")

# Feature Engineering
df["day"] = df["date"].dt.dayofweek
df["lag_1"] = df["qty_sold"].shift(1)
df = df.dropna()

# Features and target
X = df[["day", "lag_1"]]
y = df["qty_sold"]

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# Prediction
pred = model.predict(X)

# Error
mae = mean_absolute_error(y, pred)
print("MAE:", mae)

# Save model
joblib.dump(model, "models/model.pkl")

# Inventory Logic
lead_time = 3
demand_forecast = pred[-lead_time:].sum()

safety_stock = np.std(pred) * 1.65
reorder_point = demand_forecast + safety_stock

print("Reorder Point:", reorder_point)

# Plot
plt.plot(y.values, label="Actual")
plt.plot(pred, label="Predicted")
plt.legend()
plt.title("Sales Forecast")
plt.savefig("outputs/forecast.png")
plt.show()