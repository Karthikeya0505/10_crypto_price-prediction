from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
from datetime import datetime, timedelta

app = Flask(__name__)

# Load the saved model and scaler
model = joblib.load('gradient_boosting_model.pkl')
scaler = joblib.load('scaler.pkl')

# Load last_100.npy globally
last_100 = np.load('last_100.npy')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global last_100  # Ensure last_100 is updated across requests
    
    # Get input from user (number of days)
    num_days = int(request.form['num_days'])  # Get the number of days from the form input

    # Generate future predictions
    future_predictions = []
    current_date = datetime.now()
    for _ in range(num_days):
        next_day = model.predict(last_100)
        future_predictions.append({
            "date": (current_date + timedelta(days=len(future_predictions))).strftime("%Y-%m-%d"),
            "prediction": scaler.inverse_transform(next_day.reshape(1, -1))[0, 0]
        })
        # Update last_100 after prediction
        last_100 = np.append(last_100[:, 1:], next_day.reshape(1, 1), axis=1)

    return render_template('index.html', predictions=future_predictions)

if __name__ == '__main__':
    app.run(debug=True)
