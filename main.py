import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import requests
from datetime import datetime, timedelta

# Synthetic data generation
def generate_synthetic_data(n_hours=100):
    """Generates synthetic data for electricity demand, weather, and socioeconomic indicators."""
    dates = [datetime.now() - timedelta(hours=i) for i in range(n_hours)][::-1]
    demand = np.random.randint(1000, 2000, size=n_hours) + np.sin(np.linspace(0, 10, n_hours)) * 200
    temperature = np.random.randint(10, 30, size=n_hours) + np.cos(np.linspace(0, 10, n_hours)) * 5
    humidity = np.random.randint(50, 90, size=n_hours)
    population = np.full(n_hours, 1000000 + np.linspace(0, 1000, n_hours)) # Slowly increasing population
    
    data = {
        'datetime': dates,
        'demand': demand,
        'temperature': temperature,
        'humidity': humidity,
        'population': population
    }
    return pd.DataFrame(data)

def prepare_data(df):
    """Prepares the data for the model."""
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df = df.drop('datetime', axis=1)
    return df

def train_model(df):
    """Trains a linear regression model."""
    X = df.drop('demand', axis=1)
    y = df['demand']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"RMSE: {rmse}")
    
    return model

def forecast_demand(model, future_data):
    """Forecasts future electricity demand."""
    return model.predict(future_data)

def get_weather_forecast(city="London"):
    """Placeholder for fetching weather forecast from an API."""
    # In a real application, this would fetch data from a weather API like OpenWeatherMap.
    # For demonstration, we return synthetic weather data.
    
    # Replace 'YOUR_API_KEY' with a real API key if implementing a real API call
    # api_key = 'YOUR_API_KEY'
    # url = f'http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={api_key}'
    # response = requests.get(url)
    # data = response.json()
    # return data
    
    # Synthetic weather forecast for the next hour
    temperature = np.random.randint(15, 25)
    humidity = np.random.randint(60, 80)
    
    return temperature, humidity

# Main execution
if __name__ == "__main__":
    # 1. Generate or load historical data
    df = generate_synthetic_data(n_hours=500)
    
    # 2. Prepare the data
    df = prepare_data(df.copy())
    
    # 3. Train the model
    model = train_model(df.copy())
    
    # 4. Get current population (using the last value from the historical data)
    current_population = df['population'].iloc[-1]
    
    # 5. Get weather forecast (using the placeholder function)
    temperature, humidity = get_weather_forecast()
    
    # 6. Prepare future data for forecasting (next hour)
    now = datetime.now()
    future_data = pd.DataFrame({
        'temperature': [temperature],
        'humidity': [humidity],
        'population': [current_population + 10], # Assuming a small population increase
        'hour': [now.hour],
        'dayofweek': [now.weekday()],
        'month': [now.month]
    })
    
    # 7. Forecast demand
    predicted_demand = forecast_demand(model, future_data)
    print(f"Predicted electricity demand for the next hour: {predicted_demand[0]:.2f} MW")