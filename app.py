from flask import Flask, request, render_template
import pickle
import numpy as np

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            sqft = float(request.form["sqft"])
            bedrooms = int(request.form["bedrooms"])
            bathrooms = int(request.form["bathrooms"])

            features = np.array([[sqft, bedrooms, bathrooms]])
            prediction = model.predict(features)[0]
            prediction = round(prediction, 2)
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
