
import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense


# Page Configuration
st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

# Heading
st.title("📈 Stock Price Prediction using RNN")
st.write(
    "Predict stock closing prices using a Recurrent Neural Network."
)

st.divider()

# Sidebar
st.sidebar.header("Model Configuration")

symbol = st.sidebar.selectbox(
    "Select Stock",
    ["AAPL", "IBM", "MSFT", "GOOGL", "AMZN"]
)

epochs = st.sidebar.slider(
    "Number of Epochs",
    min_value=10,
    max_value=100,
    value=30,
    step=10
)

time_steps = 10

# API Key
try:
    API_KEY = st.secrets["ALPHA_VANTAGE_API_KEY"]
except Exception:
    API_KEY = ""

if not API_KEY:
    st.error(
        "API key missing. Please configure your "
        "Alpha Vantage API key in Streamlit secrets."
    )
    st.stop()


# Fetch Stock Data
@st.cache_data(ttl=3600)
def fetch_stock_data(symbol, api_key):

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "apikey": api_key
    }

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()
    result = response.json()

    if "Time Series (Daily)" not in result:
        message = (
            result.get("Note")
            or result.get("Information")
            or result.get("Error Message")
            or "Unable to fetch stock data."
        )
        raise ValueError(message)

    stock_data = result["Time Series (Daily)"]

    df = pd.DataFrame.from_dict(
        stock_data,
        orient="index"
    )

    df.columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    df = df.astype(float)

    return df


# Create Sequences
def create_sequences(data, time_steps):

    X = []
    y = []

    for i in range(time_steps, len(data)):

        X.append(
            data[i-time_steps:i, 0]
        )

        y.append(data[i, 0])

    X = np.array(X)
    y = np.array(y)

    X = X.reshape(
        X.shape[0],
        X.shape[1],
        1
    )

    return X, y


# Prediction Button
if st.button("Run Stock Price Prediction", type="primary"):

    try:

        with st.spinner("Fetching stock data..."):

            df = fetch_stock_data(
                symbol,
                API_KEY
            )

        if len(df) <= time_steps + 5:
            st.error("Not enough stock records for prediction.")
            st.stop()

        st.success("Stock data fetched successfully!")

        # Stock Data
        st.subheader("1. Stock Market Data")

        st.dataframe(
            df.tail(10),
            use_container_width=True
        )

        # Stock Price Graph
        st.subheader("2. Historical Closing Price")

        st.line_chart(df["Close"])

        # Data Preprocessing
        st.subheader("3. Data Preprocessing")

        data = df[["Close"]].copy()

        scaler = MinMaxScaler(
            feature_range=(0, 1)
        )

        scaled_data = scaler.fit_transform(data)

        X, y = create_sequences(
            scaled_data,
            time_steps
        )

        # Train Test Split
        train_size = int(len(X) * 0.8)

        X_train = X[:train_size]
        X_test = X[train_size:]

        y_train = y[:train_size]
        y_test = y[train_size:]

        st.write("Training records:", len(X_train))
        st.write("Testing records:", len(X_test))

        # Build RNN
        st.subheader("4. Build RNN Model")

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        model = Sequential([
            SimpleRNN(
                50,
                activation="tanh",
                input_shape=(
                    X_train.shape[1],
                    X_train.shape[2]
                )
            ),
            Dense(1)
        ])

        model.compile(
            optimizer="adam",
            loss="mean_squared_error"
        )

        with st.expander("View Model Architecture"):
            model.summary(print_fn=lambda x: st.text(x))

        # Model Training
        st.subheader("5. Model Training")

        with st.spinner("Training RNN model..."):

            history = model.fit(
                X_train,
                y_train,
                epochs=epochs,
                batch_size=8,
                validation_data=(X_test, y_test),
                verbose=0
            )

        st.success("Model training completed!")

        # Loss Graph
        st.subheader("6. Training vs Validation Loss")

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            history.history["loss"],
            label="Training Loss"
        )

        ax.plot(
            history.history["val_loss"],
            label="Validation Loss"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("RNN Training Performance")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

        # Prediction
        st.subheader("7. Stock Price Prediction")

        y_pred = model.predict(
            X_test,
            verbose=0
        )

        y_pred_actual = scaler.inverse_transform(
            y_pred
        )

        y_test_actual = scaler.inverse_transform(
            y_test.reshape(-1, 1)
        )

        # Actual vs Predicted Graph
        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            y_test_actual,
            label="Actual Price"
        )

        ax.plot(
            y_pred_actual,
            label="Predicted Price"
        )

        ax.set_title(
            f"{symbol} Actual vs Predicted Stock Price"
        )

        ax.set_xlabel("Test Trading Days")
        ax.set_ylabel("Closing Price")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

        # Evaluation Metrics
        st.subheader("8. Model Evaluation")

        mae = mean_absolute_error(
            y_test_actual,
            y_pred_actual
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test_actual,
                y_pred_actual
            )
        )

        r2 = r2_score(
            y_test_actual,
            y_pred_actual
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{mae:.4f}")
        col2.metric("RMSE", f"{rmse:.4f}")
        col3.metric("R² Score", f"{r2:.4f}")

        # Prediction Table
        st.subheader("9. Actual vs Predicted Values")

        results = pd.DataFrame({
            "Actual Price": y_test_actual.flatten(),
            "Predicted Price": y_pred_actual.flatten()
        })

        st.dataframe(
            results.tail(20),
            use_container_width=True
        )

        # Download Results
        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Results",
            data=csv,
            file_name=f"{symbol}_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Something went wrong: {e}")

st.divider()

st.caption(
    "Disclaimer: This project is for educational purposes "
    "only. Predictions are not financial advice."
)
