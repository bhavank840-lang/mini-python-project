\
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "crop_model.pkl"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

app = Flask(__name__)
model = None
model_load_error = None

try:
    if MODEL_PATH.is_file():
        model = joblib.load(MODEL_PATH)
    else:
        model_load_error = (
            "The trained model is missing. Add the dataset and run "
            "'python train_model.py' first."
        )
except Exception as exc:
    model_load_error = f"Could not load the trained model: {exc}"


@app.route("/")
def home():
    return render_template("index.html", model_ready=model is not None,
                           model_error=model_load_error)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template(
            "result.html",
            error=model_load_error or "The model is not available."
        ), 503

    try:
        values = {feature: float(request.form[feature]) for feature in FEATURES}
    except (KeyError, TypeError, ValueError):
        return render_template(
            "result.html",
            error="Please enter valid numeric values for all seven parameters."
        ), 400

    input_data = pd.DataFrame([values], columns=FEATURES)

    try:
        prediction = model.predict(input_data)[0]
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return render_template(
            "result.html",
            error=f"Prediction failed. Check that the model uses the expected "
                  f"seven features. Details: {exc}"
        ), 500

    return render_template("result.html", prediction=str(prediction))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
