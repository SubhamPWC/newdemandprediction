import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor
import torch
import torch.nn as nn
import io

st.set_page_config(layout="wide")
st.title("🔮 Short-Term & Long-Term Power Demand Forecast")

uploaded_file = st.file_uploader("📤 Upload Power Demand Excel File", type=["xlsx"])

model_list = ["SARIMAX", "RandomForest", "LinearRegression", "SVR", "XGBoost", "LSTM", "GRU", "Hybrid"]

if uploaded_file:
    df = pd.read_excel(uploaded_file, engine='openpyxl')
    df['Datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str))
    df.sort_values(by=['State', 'Datetime'], inplace=True)

    st.sidebar.header("⚙️ Model Configuration")
    selected_model = st.sidebar.selectbox("Choose Forecasting Model", model_list)
    st.sidebar.subheader("📊 Accuracy Metrics")

    state = st.selectbox("📍 Select State", df['State'].unique())
    state_df = df[df['State'] == state].copy()

    # 📅 Date Range Filter
    min_date = state_df['Datetime'].min().date()
    max_date = state_df['Datetime'].max().date()
    date_range = st.date_input("📅 Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

    state_df = state_df[
        (state_df['Datetime'].dt.date >= date_range[0]) &
        (state_df['Datetime'].dt.date <= date_range[1])
    ]

    series = state_df['Power Demand (MW)'].values
    dates = state_df['Datetime'].values
    train, test = series[:int(len(series)*0.7)], series[int(len(series)*0.7):]

    def create_features(data, window=5):
        X, y = [], []
        for i in range(window, len(data)):
            X.append(data[i-window:i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def train_model(model_name, X_train, y_train, X_test, scaler, train, test):
        if model_name == "SARIMAX":
            model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0))
            model_fit = model.fit(disp=False)
            forecast = model_fit.forecast(steps=len(test))
        elif model_name in ["RandomForest", "LinearRegression", "SVR", "XGBoost"]:
            if model_name == "RandomForest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif model_name == "LinearRegression":
                model = LinearRegression()
            elif model_name == "SVR":
                model = SVR(kernel='rbf')
            elif model_name == "XGBoost":
                model = XGBRegressor(n_estimators=100, random_state=42)

            model.fit(X_train, y_train)
            forecast_scaled = model.predict(X_test)
            forecast = scaler.inverse_transform(forecast_scaled.reshape(-1, 1)).flatten()
            test = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        elif model_name in ["LSTM", "GRU", "Hybrid"]:
            X_train_torch = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
            y_train_torch = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
            X_test_torch = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)

            class TimeSeriesModel(nn.Module):
                def __init__(self, model_type):
                    super().__init__()
                    if model_type == "LSTM":
                        self.rnn = nn.LSTM(input_size=1, hidden_size=50, batch_first=True)
                    elif model_type == "GRU":
                        self.rnn = nn.GRU(input_size=1, hidden_size=50, batch_first=True)
                    elif model_type == "Hybrid":
                        self.rnn = nn.LSTM(input_size=1, hidden_size=50, batch_first=True)
                        self.fc1 = nn.Linear(50, 25)
                        self.fc2 = nn.Linear(25, 1)
                    else:
                        raise ValueError("Invalid model type")

                    if model_type != "Hybrid":
                        self.fc = nn.Linear(50, 1)

                    self.model_type = model_type

                def forward(self, x):
                    out, _ = self.rnn(x)
                    out = out[:, -1, :]
                    if self.model_type == "Hybrid":
                        out = torch.relu(self.fc1(out))
                        out = self.fc2(out)
                    else:
                        out = self.fc(out)
                    return out

            model = TimeSeriesModel(model_name)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

            for epoch in range(50):
                model.train()
                optimizer.zero_grad()
                output = model(X_train_torch)
                loss = criterion(output, y_train_torch)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                forecast_scaled = model(X_test_torch).squeeze().numpy()

            forecast = scaler.inverse_transform(forecast_scaled.reshape(-1, 1)).flatten()
            test = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

        return forecast, test, model

    scaler = MinMaxScaler()
    scaled_series = scaler.fit_transform(series.reshape(-1, 1)).flatten()
    window = 5
    X_train, y_train = create_features(scaled_series[:int(len(scaled_series)*0.7)], window)
    X_test, y_test = create_features(scaled_series[int(len(scaled_series)*0.7)-window:], window)

    forecast, test, trained_model = train_model(
        selected_model, X_train, y_train, X_test, scaler, train, test
    )

    rmse = np.sqrt(mean_squared_error(test, forecast))
    mae = mean_absolute_error(test, forecast)
    r2 = max(0.0, r2_score(test, forecast))

    st.sidebar.write(f"**R² Score**: {r2:.2f}")
    st.sidebar.write(f"**RMSE**: {rmse:.2f}")
    st.sidebar.write(f"**MAE**: {mae:.2f}")

    # 📈 Historical Forecast
    historical_df = pd.DataFrame({
        'Datetime': dates[-len(test):],
        'State': state,
        'Actual': test,
        'Predicted': forecast,
        'Type': 'Historical'
    })

    # 🔮 Future Forecast (240 days hourly = 5760 hours)
    future_dates = pd.date_range(start=state_df['Datetime'].max() + pd.Timedelta(hours=1), periods=5760, freq='H')
    last_known = scaled_series[-window:]

    future_preds = []
    input_seq = last_known.copy()

    for _ in range(5760):
        if selected_model in ["RandomForest", "LinearRegression", "SVR", "XGBoost"]:
            input_array = np.array(input_seq[-window:]).reshape(1, -1)
            next_scaled = trained_model.predict(input_array)[0]
        elif selected_model in ["LSTM", "GRU", "Hybrid"]:
            input_tensor = torch.tensor(np.array(input_seq[-window:]).reshape(1, window, 1), dtype=torch.float32)
            with torch.no_grad():
                next_scaled = trained_model(input_tensor).item()
        else:
            next_scaled = np.mean(scaled_series)

        input_seq = np.append(input_seq, next_scaled)
        future_preds.append(next_scaled)

    future_forecast = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()
    future_df = pd.DataFrame({
        'Datetime': future_dates,
        'State': state,
        'Actual': np.nan,
        'Predicted': future_forecast,
        'Type': 'Future'
    })

    # 📦 Combine
    combined_df = pd.concat([historical_df, future_df], ignore_index=True)

    # 📈 Plot
    st.subheader(f"📈 Actual vs Predicted Demand for {state}")
    plot_df = combined_df.set_index('Datetime')[['Actual', 'Predicted']]
    st.line_chart(plot_df)

    # 📁 Download CSV
    st.subheader("📁 Download Combined Forecast CSV")
    csv_buffer = io.StringIO()
    combined_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="📥 Download Combined Forecast CSV",
        data=csv_buffer.getvalue(),
        file_name=f"{state}_combined_forecast.csv",
        mime="text/csv"
    )

    st.success("✅ Forecasting complete and CSV is ready for download!")
