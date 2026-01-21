import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load CSV
data = pd.read_csv("dataset/stock.csv")

# 🔍 DEBUG: show first rows and column types
print(data.head())
print(data.dtypes)

# ✅ USE ONLY CLOSE COLUMN
close_prices = data['Close']

# ✅ FORCE numeric conversion (THIS FIXES YOUR ERROR)
close_prices = pd.to_numeric(close_prices, errors='coerce')

# ✅ REMOVE any invalid rows
close_prices = close_prices.dropna()

# Convert to numpy array
prices = close_prices.values.reshape(-1, 1)

# Scale data
scaler = MinMaxScaler(feature_range=(0,1))
scaled = scaler.fit_transform(prices)

# Create sequences
X, y = [], []
for i in range(60, len(scaled)):
    X.append(scaled[i-60:i, 0])
    y.append(scaled[i, 0])

X, y = np.array(X), np.array(y)
X = X.reshape(X.shape[0], X.shape[1], 1)

# LSTM model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60,1)),
    LSTM(50),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=5, batch_size=32)

model.save("models/stock_lstm.h5")
print("LSTM Model Saved Successfully")
