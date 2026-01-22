from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model/breast_cancer_model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        data = {
            "mean radius": float(request.form["radius_mean"]),
            "mean texture": float(request.form["texture_mean"]),
            "mean perimeter": float(request.form["perimeter_mean"]),
            "mean area": float(request.form["area_mean"]),
            "mean concavity": float(request.form["concavity_mean"])
        }

        df = pd.DataFrame([data])
        result = model.predict(df)[0]

        prediction = "Benign" if result == 1 else "Malignant"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
