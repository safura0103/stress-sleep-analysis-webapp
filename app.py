from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    screen_time = float(request.form['screen_time'])
    sleep = float(request.form['sleep'])

    input_data = np.array([[screen_time, sleep]])
    prediction = model.predict(input_data)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted Stress Level: {round(prediction,2)}"
    )

if __name__ == "__main__":
    app.run(debug=True)