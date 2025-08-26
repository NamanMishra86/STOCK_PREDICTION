import numpy as np  #data ko mange krna
import pandas as pd
import yfinance as yf #Yahoo Finance se stock data dawonlod krne ke liye
import matplotlib.pyplot as plt #graph banane ke liye
from sklearn.preprocessing import MinMaxScaler #data ko 0 or 1 ke bich normalize karne ke liye (LSTM ko samjne ke liye)
from keras.models import Sequential #machine learning ka deep learing model
from keras.layers import LSTM, Dense #

# Step 1: Download stock data
data = yf.download('AAPL', start='2015-01-01', end='2025-01-01')
close_prices = data['Close'].values.reshape(-1, 1)

# Step 2: Normalize data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# Step 3: Prepare training data
x_train, y_train = [], []
for i in range(60, len(scaled_data) - 200):  # keep last 200 for testing
    x_train.append(scaled_data[i-60:i, 0])
    y_train.append(scaled_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Step 4: Build LSTM model
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(LSTM(units=50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(x_train, y_train, epochs=20, batch_size=32, shuffle=False)

# Step 5: Prepare testing data
test_data = scaled_data[-260:]  # last 260 points (60 for input + 200 test)
x_test, y_test = [], []
for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])
    y_test.append(test_data[i, 0])

x_test, y_test = np.array(x_test), np.array(y_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# Predictions
predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))

# Plot results
plt.figure(figsize=(12, 6))
plt.plot(y_test_rescaled, color="blue", label="Actual Price")
plt.plot(predictions, color="red", label="Predicted Price")
plt.title("Stock Price Prediction (AAPL)")
plt.xlabel("Days")
plt.ylabel("Price (USD)")
plt.legend()
plt.show()

