**🧠 Machine Learning Project: Image Classification & Stock Price Prediction**

This project demonstrates the implementation of Machine Learning and Deep Learning techniques for:

Image Classification – Classifying images as Cat or Dog using a CNN model

Stock Price Prediction – Predicting stock prices using Linear Regression and LSTM

The project is built using Python, TensorFlow, OpenCV, Flask, and is executed entirely in VS Code.


**📌 Project Objectives**

To classify images into Cat or Dog

To predict future stock prices using historical data

To deploy trained models using a Flask web application

To provide a simple frontend UI for user interaction


**🛠️ Technologies & Libraries Used**
| Technology         | Purpose                           |
| ------------------ | --------------------------------- |
| Python             | Core programming language         |
| TensorFlow / Keras | Deep learning models (CNN & LSTM) |
| OpenCV             | Image preprocessing               |
| NumPy              | Numerical operations              |
| Pandas             | Data handling                     |
| Scikit-learn       | Scaling & regression              |
| Matplotlib         | Graph visualization               |
| Flask              | Backend web framework             |
| HTML / CSS         | Frontend UI                       |


**📂 Project Structure**
ML-Image-Classification-Stock-Forecasting/
│
├── app.py                     # Flask application
├── requirements.txt           # Required libraries
│
├── dataset/
│   ├── cats/
│   └── dogs/
│
├── training/
│   ├── train_cnn.py            # CNN training script
│   ├── train_lstm.py           # LSTM training script
│
├── models/
│   ├── cnn_cat_dog.h5          # Saved CNN model
│   └── stock_lstm.h5           # Saved LSTM model
│
├── templates/
│   └── index.html              # Frontend UI
│
├── static/
│   └── style.css               # Styling
│
└── dataset/
    └── stock.csv               # Stock price dataset


**🧠 Machine Learning Models Used**
🔹 Image Classification

    Convolutional Neural Network (CNN)

    Binary Classification (Cat vs Dog)

    Sigmoid activation function

    Binary Crossentropy loss

🔹 Stock Prediction

    Linear Regression (baseline)

    LSTM (Long Short-Term Memory)

    Time-series forecasting using past 60 days

    Scaled data using MinMaxScaler


**📸 Screenshots**

**🔹 Home Page**

Main interface where the user selects:

Cat/Dog Image Classification

Stock Price Prediction
<img width="1902" height="969" alt="image" src="https://github.com/user-attachments/assets/3bb8dd3c-462b-4311-91c4-0992d4d14b11" />


**🔹 Cat & Dog Classification**

Image upload interface

Displays predicted class (Cat / Dog)
<img width="1895" height="968" alt="image" src="https://github.com/user-attachments/assets/2879f071-8a72-492e-a2c4-300fe795309e" />


**🔹 Stock Price Prediction**

Shows:

Past stock prices

Predicted future prices

Line graph visualization
<img width="1895" height="969" alt="image" src="https://github.com/user-attachments/assets/ff662669-9c13-4cf3-bddf-6c8944f04880" />


**🚀 Future Scope**

This project can be further enhanced in the following ways:

🔹 Improve model accuracy using data augmentation

🔹 Use pretrained models like VGG16, ResNet for image classification

🔹 Predict multiple future stock prices more accurately

🔹 Add real-time stock data using APIs

🔹 Deploy the application on cloud platforms like AWS or Render

🔹 Add user authentication and dashboards

🔹 Optimize performance using GPU acceleration

🔹 Convert the application into a mobile app



