import requests
import numpy as np
from sklearn.linear_model import LinearRegression

# Mock historical data parameters to train our baseline regression equation
# Columns: [Temperature, Humidity, Pressure]
X_historical = np.array([[30, 85, 1008], [25, 90, 1005], [22, 95, 1002], [35, 40, 1012], [28, 60, 1010]])
# Target: Rainfall Volume in mm
y_historical = np.array([12.5, 25.0, 45.2, 0.0, 2.1])

def fetch_and_predict():
    print("[System] Streaming atmospheric feeds via API...")
    url = "https://wttr.in/Mumbai?format=j1"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Parse current live features from nested JSON payload
        current = data['current_condition'][0]
        live_temp = float(current['temp_C'])
        live_humidity = float(current['humidity'])
        live_pressure = float(current['pressure'])
        
        print(f"-> Live Feed Parsed: Temp: {live_temp}°C, Humidity: {live_humidity}%, Pressure: {live_pressure}hPa")
        
        # Initialize and fit our Linear Regression model
        model = LinearRegression()
        model.fit(X_historical, y_historical)
        
        # Reshape live input feature vector for single item prediction
        live_features = np.array([[live_temp, live_humidity, live_pressure]])
        predicted_rainfall = model.predict(live_features)[0]
        
        print("\n================ AI INFERENCE RESULT ================")
        print(f"Predicted Rainfall Volume: {max(0, round(predicted_rainfall, 2))} mm")
        print("=====================================================")
        
    except Exception as e:
        print(f"[Error] Pipeline failure during ingestion/inference: {e}")

if __name__ == "__main__":
    fetch_and_predict()
