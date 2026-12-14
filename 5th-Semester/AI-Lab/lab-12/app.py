from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the saved dictionary (contains 'model' and 'accuracy')
# Make sure you run train_model.py before running this app
try:
    saved_data = joblib.load("model/model.joblib")
    model = saved_data["model"]
    test_accuracy = f"{saved_data['accuracy'] * 100:.2f}%"
except FileNotFoundError:
    print("Error: model/model.joblib not found. Please run train_model.py first.")
    model = None
    test_accuracy = "N/A"

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    error = ""
    inputs = {"sweetness": "", "sourness": "", "weight_g": ""}

    if request.method == "POST":
        try:
            # Get values from form
            sweetness = float(request.form.get("sweetness", ""))
            sourness = float(request.form.get("sourness", ""))
            weight_g = float(request.form.get("weight_g", ""))
            
            # Store inputs to display back on the page
            inputs = {"sweetness": sweetness, "sourness": sourness, "weight_g": weight_g}

            # Validation Logic
            if not (0 <= sweetness <= 10 and 0 <= sourness <= 10):
                error = "Error: Sweetness and Sourness must be between 0 and 10."
            elif not (50 <= weight_g <= 300):
                error = "Error: Weight must be between 50 and 300 grams."
            else:
                # If valid, make prediction
                if model:
                    # Create a DataFrame with the exact feature names used in training
                    fruit_data = pd.DataFrame({
                        "sweetness": [sweetness],
                        "sourness": [sourness],
                        "weight_g": [weight_g]
                    })
                    result = model.predict(fruit_data)[0]
                else:
                    error = "Model is not loaded. Please train the model first."

        except ValueError:
            error = "Error: Please enter valid numeric values."

    return render_template("index.html", result=result, error=error, inputs=inputs, accuracy=test_accuracy)

if __name__ == "__main__":
    app.run(debug=True)