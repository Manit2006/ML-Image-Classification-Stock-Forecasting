from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import os

# ===============================
# Flask App
# ===============================
app = Flask(__name__)

# ===============================
# Load Models
# ===============================
cnn_model = tf.keras.models.load_model(
    "models/cnn_cat_dog.h5"
)

lstm_model = tf.keras.models.load_model(
    "models/stock_lstm.h5",
    compile=False   # IMPORTANT FIX
)

# ===============================
# Load & Prepare Stock Data
# ===============================
data = pd.read_csv("dataset/stock.csv")

data['Close'] = pd.to_numeric(data['Close'], errors='coerce')
data.dropna(inplace=True)

close_prices = data['Close'].values.reshape(-1, 1)

scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(close_prices)

# ===============================
# Home Route
# ===============================
@app.route('/')
def home():
    return render_template("index.html")

# ===============================
# Cat vs Dog Prediction
# ===============================
@app.route('/predict_image', methods=['POST'])
def predict_image():
    file = request.files['image']

    img = cv2.imdecode(
        np.frombuffer(file.read(), np.uint8),
        cv2.IMREAD_COLOR
    )
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = img.reshape(1, 128, 128, 3)

    prediction = cnn_model.predict(img)
    result = "Dog 🐶" if prediction[0][0] > 0.5 else "Cat 🐱"

    return render_template(
        "index.html",
        image_result=result
    )

# ===============================
# Stock Prediction (PAST + FUTURE + GRAPH)
# ===============================
@app.route('/predict_stock', methods=['POST'])
def predict_stock():

    # ---- 1. Past Prices (Last 60 days)
    past_prices = close_prices[-60:]

    scaled_data = scaler.transform(past_prices)

    # ---- 2. Predict Multiple Future Days
    future_days = 7
    predictions = []

    temp_input = scaled_data.copy()

    for _ in range(future_days):
        X = temp_input.reshape(1, 60, 1)
        pred = lstm_model.predict(X)
        predictions.append(pred[0][0])

        temp_input = np.append(temp_input[1:], pred, axis=0)

    future_prices = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    )

    # ---- 3. Plot Past + Future Prices
    plt.figure(figsize=(8, 4))
    plt.plot(range(60), past_prices.flatten(), label="Past Prices")
    plt.plot(
        range(60, 60 + future_days),
        future_prices.flatten(),
        label="Predicted Prices"
    )

    plt.xlabel("Days")
    plt.ylabel("Stock Price")
    plt.title("Stock Price Prediction")
    plt.legend()

    # Save plot
    graph_path = "static/stock_plot.png"
    plt.savefig(graph_path)
    plt.close()

    # ---- 4. Output First Predicted Price
    future_list = [f"Day {i+1}: ₹ {price[0]:.2f}" 
               for i, price in enumerate(future_prices)]

    return render_template(
    "index.html",
    stock_result=future_list,
    stock_graph=True
)

    

# ===============================
# Run App
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
