import os
from datetime import datetime

import joblib
import pandas as pd

from flask import Flask, render_template, request, redirect, url_for, session

# Initialize Flask
app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "heart_disease_secret_key",
)

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model folder path
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ---------------- LOAD MACHINE LEARNING FILES ----------------

try:
    model = joblib.load(
        os.path.join(MODEL_DIR, "heart_disease_model.pkl")
    )

    target_encoder = joblib.load(
        os.path.join(MODEL_DIR, "target_encoder.pkl")
    )

    feature_columns = joblib.load(
        os.path.join(MODEL_DIR, "feature_columns.pkl")
    )

    categorical_options = {
        "sex": ("Male", "Female", "Others"),
        "chest_pain_type": (
            "Asymptomatic",
            "Atypical angina",
            "Non-anginal pain",
            "Typical angina",
        ),
        "fasting_blood_sugar": (
            "Greater than 120 mg/ml",
            "Lower than 120 mg/ml",
        ),
        "rest_ecg": (
            "Left ventricular hypertrophy",
            "Normal",
            "ST-T wave abnormality",
        ),
        "exercise_induced_angina": ("No", "Yes"),
        "slope": ("Downsloping", "Flat", "Upsloping"),
        "vessels_colored_by_flourosopy": (
            "Zero",
            "One",
            "Two",
            "Three",
            "Four",
        ),
        "thalassemia": (
            "Fixed Defect",
            "No",
            "Normal",
            "Reversable Defect",
        ),
    }

    print("All ML files loaded successfully!")

except Exception as e:
    print("Error loading ML files:", repr(e))
    raise


def assess_clinical_risk(input_values):
    """Conservative educational screening adjustment for severe clinical combinations."""
    risk_score = 0

    try:
        age = float(input_values["age"])
        if age >= 55:
            risk_score += 1
        if age >= 65:
            risk_score += 1

        if float(input_values["resting_blood_pressure"]) >= 140:
            risk_score += 1
        if float(input_values["cholestoral"]) >= 240:
            risk_score += 1

        if str(input_values["fasting_blood_sugar"]).lower().startswith("greater"):
            risk_score += 1
        if str(input_values["rest_ecg"]).lower() in (
            "left ventricular hypertrophy",
            "st-t wave abnormality",
        ):
            risk_score += 1
        if str(input_values["exercise_induced_angina"]).lower() == "yes":
            risk_score += 2

        oldpeak = float(input_values["oldpeak"])
        if oldpeak >= 2:
            risk_score += 2
        elif oldpeak >= 1:
            risk_score += 1

        if str(input_values["chest_pain_type"]).lower() == "asymptomatic":
            risk_score += 2
        if str(input_values["slope"]).lower() in ("flat", "downsloping"):
            risk_score += 1

        vessels = str(input_values["vessels_colored_by_flourosopy"]).lower()
        if vessels in ("two", "three", "four"):
            risk_score += 2
        elif vessels == "one":
            risk_score += 1

        if str(input_values["thalassemia"]).lower() in (
            "fixed defect",
            "reversable defect",
        ):
            risk_score += 2
    except (KeyError, TypeError, ValueError):
        return 0

    return risk_score


# ---------------- HOME PAGE ----------------

@app.route("/")
def home():
    return render_template("login.html")


@app.route("/index")
def index():
    return render_template("index.html")


# ---------------- LOGIN PAGE ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "GET":
        return redirect(url_for("home"))

    username = request.form.get("username")
    password = request.form.get("password")

    if username and password:
        session["username"] = username
        return redirect(url_for("dashboard"))

    return render_template(
        "login.html",
        error="Please enter username and password."
    )


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("home"))

    return render_template(
        "dashboard.html",
        username=session["username"],
        feature_columns=feature_columns,
        categorical_options=categorical_options
    )


# ---------------- ANALYTICS DASHBOARD ----------------

@app.route("/analytics")
def analytics():
    if "username" not in session:
        return redirect(url_for("home"))

    history = session.get("prediction_history", [])
    total_predictions = len(history)
    high_risk = sum(
        1 for item in history
        if "High Risk" in item["prediction"]
    )
    low_risk = total_predictions - high_risk

    high_percent = (
        round((high_risk / total_predictions) * 100, 1)
        if total_predictions else 0
    )
    low_percent = (
        round((low_risk / total_predictions) * 100, 1)
        if total_predictions else 0
    )

    return render_template(
        "analytics.html",
        username=session["username"],
        history=list(reversed(history[-10:])),
        total_predictions=total_predictions,
        high_risk=high_risk,
        low_risk=low_risk,
        high_percent=high_percent,
        low_percent=low_percent,
    )


# ---------------- HEART DISEASE PREDICTION ----------------

@app.route("/predict", methods=["POST"])
def predict():

    if "username" not in session:
        return redirect(url_for("home"))

    try:
        input_values = {}

        # Collect input values from HTML form
        for feature in feature_columns:

            value = request.form.get(feature)

            if value is None or value.strip() == "":
                return render_template(
                    "dashboard.html",
                    error=f"Please enter {feature}",
                    username=session["username"],
                    feature_columns=feature_columns,
                    categorical_options=categorical_options
                )

            input_values[feature] = (
                value.strip()
                if feature.lower() in categorical_options
                else float(value)
            )

        # Create DataFrame
        input_data = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Decode prediction
        decoded_prediction = target_encoder.inverse_transform(
            [int(prediction)]
        )[0]

        # Determine result
        positive_labels = [
            "1", "1.0", "yes", "true",
            "positive", "presence", "disease"
        ]

        model_high_risk = str(decoded_prediction).lower() in positive_labels
        clinical_risk_score = assess_clinical_risk(input_values)
        clinical_high_risk = clinical_risk_score >= 5

        if model_high_risk or clinical_high_risk:
            result = "High Risk of Heart Disease"
        else:
            result = "Low Risk of Heart Disease"

        # Calculate prediction probability
        probability = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            model_classes = list(model.classes_)

            if result == "High Risk of Heart Disease":
                high_class_index = model_classes.index(1)
                probability = round(
                    float(probabilities[high_class_index]) * 100,
                    2,
                )
            else:
                low_class_index = model_classes.index(0)
                probability = round(
                    float(probabilities[low_class_index]) * 100,
                    2,
                )

        history = session.get("prediction_history", [])
        history.append({
            "prediction": result,
            "actual_result": str(decoded_prediction),
            "probability": probability,
            "username": session["username"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
        session["prediction_history"] = history[-100:]

        return render_template(
            "result.html",
            prediction=result,
            actual_result=decoded_prediction,
            probability=probability
        )

    except Exception as e:

        return render_template(
            "dashboard.html",
            error=f"Prediction Error: {str(e)}",
            username=session["username"],
            feature_columns=feature_columns,
            categorical_options=categorical_options
        )


# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():

    session.clear()
    return redirect(url_for("home"))


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)