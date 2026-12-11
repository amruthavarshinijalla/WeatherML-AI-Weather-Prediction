
"""
app.py
======
WeatherML Flask Backend

Features:
  - Loads trained ML models from model.pkl
  - Fetches live weather from OpenWeatherMap
  - Caches API responses for 10 minutes
  - Predicts temperature, weather condition and rain probability
  - Logs predictions to SQLite
  - Provides prediction history and database statistics

Run:
    python app.py

Open:
    http://127.0.0.1:5000
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import sqlite3
import numpy as np
import requests
import datetime
import os
import time


# ============================================================
# FLASK CONFIGURATION
# ============================================================

app = Flask(__name__, static_folder=".")
CORS(app)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


# ============================================================
# CONFIGURATION
# ============================================================

OWM_API_KEY = os.getenv("OWM_API_KEY")

OWM_BASE = "https://api.openweathermap.org/data/2.5"

DB_PATH = "weather.db"
MODEL_PATH = "model.pkl"

# Cache configuration
weather_cache = {}
CACHE_DURATION = 600  # 10 minutes


if not OWM_API_KEY:
    raise ValueError(
        "OWM_API_KEY is missing. Set your OpenWeatherMap API key "
        "as an environment variable before starting Flask."
    )


# ============================================================
# LOAD TRAINED ML MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model.pkl not found. Run python train_model.py first."
    )


with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)


reg_temp = bundle["reg_temp"]
clf_cond = bundle["clf_cond"]
reg_rain = bundle["reg_rain"]

le = bundle["label_enc"]
scaler = bundle.get("scaler", None)

FEATURES = bundle["features"]

MODEL_ACC = bundle["condition_accuracy"]
TEMP_MAE = bundle.get("temp_mae", "N/A")

USE_XGB = bundle.get("used_xgboost", False)
REAL_DATA = bundle.get("trained_on_real", False)


algo = "XGBoost" if USE_XGB else "Random Forest"

data_src = "real data" if REAL_DATA else "synthetic data"

print("\n======================================")
print("       WeatherML - ML Backend")
print("======================================")

print(f"[APP] Model loaded: {algo}")
print(f"[APP] Training data: {data_src}")
print(f"[APP] Condition accuracy: {MODEL_ACC}%")
print(f"[APP] Temperature MAE: {TEMP_MAE}°C")


# ============================================================
# WEATHER API WITH CACHING
# ============================================================

def get_weather_data(endpoint, city):

    cache_key = (endpoint, city.lower())

    current_time = time.time()

    # Check whether cached data exists
    if cache_key in weather_cache:

        cached_time, cached_data = weather_cache[cache_key]

        # Check whether cache is still valid
        if current_time - cached_time < CACHE_DURATION:

            print(f"[CACHE] Using cached {endpoint} data for {city}")

            return cached_data

    # Request fresh weather data
    url = f"{OWM_BASE}/{endpoint}"

    params = {
        "q": city,
        "units": "metric",
        "appid": OWM_API_KEY
    }

    print(f"[API] Fetching {endpoint} data for {city}")

    response = requests.get(
        url,
        params=params,
        timeout=10
    )

    # Handle API errors
    if response.status_code == 404:
        raise ValueError(f"City '{city}' not found.")

    response.raise_for_status()

    result = response.json()

    # Store fresh response in cache
    weather_cache[cache_key] = (
        current_time,
        result
    )

    return result


def fetch_live_weather(city: str) -> dict:

    return get_weather_data("weather", city)


def fetch_forecast(city: str) -> dict:

    return get_weather_data("forecast", city)


# ============================================================
# MACHINE LEARNING PREDICTION
# ============================================================

def ml_predict(
    month: int,
    hour: int,
    humidity: float,
    pressure: float,
    wind_speed: float,
    dew_point: float = None,
    cloud_cover: float = None,
    visibility: float = None
) -> dict:

    # Build feature dictionary
    all_vals = {

        "month": month,

        "hour": hour,

        "humidity": humidity,

        "pressure": pressure,

        "wind_speed": wind_speed,

        "dew_point": (
            dew_point
            if dew_point is not None
            else (humidity - (100 - humidity) / 5)
        ),

        "cloud_cover": (
            cloud_cover
            if cloud_cover is not None
            else 50.0
        ),

        "visibility": (
            visibility
            if visibility is not None
            else 10.0
        )
    }

    # Create feature array in training order
    X = np.array([
        [all_vals[f] for f in FEATURES]
    ])

    # Apply scaler if available
    if scaler is not None:

        X = scaler.transform(X)

    # Temperature prediction
    pred_temp = float(
        reg_temp.predict(X)[0]
    )

    # Weather condition prediction
    pred_cond_enc = clf_cond.predict(X)[0]

    pred_cond = le.inverse_transform(
        [pred_cond_enc]
    )[0]

    # Rain probability prediction
    pred_rain = float(
        np.clip(reg_rain.predict(X)[0], 0, 1)
    )

    # Model confidence
    proba = clf_cond.predict_proba(X)[0]

    confidence = float(
        np.max(proba) * 100
    )

    return {

        "ml_temperature": round(pred_temp, 1),

        "ml_condition": str(pred_cond),

        "ml_rain_prob": round(pred_rain * 100, 1),

        "ml_confidence": round(confidence, 1)

    }


# ============================================================
# SQLITE DATABASE
# ============================================================

def log_prediction(city: str, pred: dict):

    try:

        conn = sqlite3.connect(DB_PATH)

        conn.execute(
            """
            INSERT INTO predictions
            (
                city,
                predicted_at,
                temperature,
                condition,
                rain_prob,
                confidence
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,

            (
                city,

                datetime.datetime.utcnow().isoformat(),

                pred["ml_temperature"],

                pred["ml_condition"],

                pred["ml_rain_prob"],

                pred["ml_confidence"]
            )
        )

        conn.commit()

        conn.close()

        print(f"[DB] Prediction saved for {city}")

    except Exception as e:

        print(f"[DB] Log error: {e}")


# ============================================================
# FRONTEND ROUTE
# ============================================================

@app.route("/")
def index():

    return send_from_directory(
        ".",
        "weather_app.html"
    )


# ============================================================
# WEATHER PREDICTION API
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True) or {}

    city = data.get("city", "").strip()

    period = data.get("period", "now")

    if not city:

        return jsonify({
            "error": "City name is required."
        }), 400

    # --------------------------------------------------------
    # 1. FETCH LIVE WEATHER AND FORECAST
    # --------------------------------------------------------

    try:

        live = fetch_live_weather(city)

        forecast = fetch_forecast(city)

    except ValueError as e:

        return jsonify({
            "error": str(e)
        }), 404

    except requests.exceptions.HTTPError as e:

        status = e.response.status_code if e.response is not None else 502

        if status == 429:

            return jsonify({
                "error": (
                    "OpenWeatherMap request limit exceeded. "
                    "Please wait before trying again and check your API usage."
                )
            }), 429

        if status == 401:

            return jsonify({
                "error": (
                    "OpenWeatherMap API key is invalid or not yet activated."
                )
            }), 502

        return jsonify({
            "error": f"Weather API returned HTTP {status}."
        }), 502

    except requests.exceptions.Timeout:

        return jsonify({
            "error": "Weather API request timed out. Please try again."
        }), 504

    except requests.exceptions.RequestException as e:

        return jsonify({
            "error": f"Weather API connection failed: {str(e)}"
        }), 502

    except Exception as e:

        return jsonify({
            "error": f"Unexpected error: {str(e)}"
        }), 500

    # --------------------------------------------------------
    # 2. EXTRACT WEATHER FEATURES
    # --------------------------------------------------------

    now = datetime.datetime.utcnow()

    month = now.month

    hour = now.hour

    humidity = live["main"]["humidity"]

    pressure = live["main"]["pressure"]

    wind_spd = live["wind"]["speed"] * 3.6

    temp_live = live["main"]["temp"]

    cloud_cover = live["clouds"]["all"]

    visibility = live.get("visibility", 10000) / 1000

    dew_point = temp_live - ((100 - humidity) / 5)

    # --------------------------------------------------------
    # 3. RUN ML PREDICTION
    # --------------------------------------------------------

    try:

        ml = ml_predict(
            month,
            hour,
            humidity,
            pressure,
            wind_spd,
            dew_point=dew_point,
            cloud_cover=cloud_cover,
            visibility=visibility
        )

    except Exception as e:

        print(f"[ML] Prediction error: {e}")

        return jsonify({
            "error": f"ML prediction failed: {str(e)}"
        }), 500

    # --------------------------------------------------------
    # 4. SAVE PREDICTION TO SQLITE
    # --------------------------------------------------------

    log_prediction(city, ml)

    # --------------------------------------------------------
    # 5. BUILD RESPONSE
    # --------------------------------------------------------

    response = {

        "city": live["name"],

        "country": live["sys"]["country"],

        "coord": live["coord"],

        "timezone": live["timezone"],

        # Live weather information
        "live": {

            "temperature": round(live["main"]["temp"], 1),

            "feels_like": round(live["main"]["feels_like"], 1),

            "humidity": humidity,

            "pressure": pressure,

            "wind_speed": round(wind_spd, 1),

            "wind_deg": live["wind"].get("deg", 0),

            "wind_gust": round(
                live["wind"].get("gust", 0) * 3.6,
                1
            ),

            "visibility": visibility,

            "clouds": cloud_cover,

            "rain_1h": live.get("rain", {}).get("1h", 0),

            "condition": live["weather"][0]["main"],

            "description": live["weather"][0]["description"],

            "sunrise": live["sys"]["sunrise"],

            "sunset": live["sys"]["sunset"]

        },

        # ML prediction results
        "ml": ml,

        # Model information
        "model_info": {

            "name": algo,

            "accuracy": MODEL_ACC,

            "temp_mae": TEMP_MAE,

            "features": FEATURES,

            "real_data": REAL_DATA

        }

    }

    # --------------------------------------------------------
    # 6. ATTACH FORECAST
    # --------------------------------------------------------

    if forecast:

        response["forecast"] = forecast["list"]

    return jsonify(response)


# ============================================================
# PREDICTION HISTORY API
# ============================================================

@app.route("/history", methods=["GET"])
def history():

    try:

        conn = sqlite3.connect(DB_PATH)

        rows = conn.execute(
            """
            SELECT
                city,
                predicted_at,
                temperature,
                condition,
                rain_prob,
                confidence
            FROM predictions
            ORDER BY id DESC
            LIMIT 20
            """
        ).fetchall()

        conn.close()

        cols = [
            "city",
            "predicted_at",
            "temperature",
            "condition",
            "rain_prob",
            "confidence"
        ]

        return jsonify([
            dict(zip(cols, row))
            for row in rows
        ])

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# ============================================================
# DATABASE STATISTICS API
# ============================================================

@app.route("/db-stats", methods=["GET"])
def db_stats():

    try:

        conn = sqlite3.connect(DB_PATH)

        count = conn.execute(
            "SELECT COUNT(*) FROM weather_history"
        ).fetchone()[0]

        pred_count = conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]

        conn.close()

        return jsonify({

            "training_rows": count,

            "total_predictions": pred_count

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# ============================================================
# MODEL INFORMATION API
# ============================================================

@app.route("/model-info", methods=["GET"])
def model_info():

    return jsonify({

        "algorithm": algo,

        "condition_accuracy": MODEL_ACC,

        "temperature_mae": TEMP_MAE,

        "features": FEATURES,

        "trained_on_real_data": REAL_DATA

    })


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n[APP] Starting WeatherML Flask server...")

    print("[APP] Weather caching: 10 minutes")

    print("[APP] Open http://127.0.0.1:5000")

    app.run(
        debug=True,
        port=5000
    )
