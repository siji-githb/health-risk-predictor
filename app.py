from flask import Flask, request, render_template
import joblib

# Initialize the Flask application
# Note: By default, Flask looks for HTML files in a folder named 'templates'.
# To keep your current folder structure, we tell it to look in the current directory ('.').
app = Flask(__name__, template_folder='.', static_folder='.', static_url_path='/')

# Load the trained Decision Tree model
model = joblib.load('ml/decision_tree_model.pkl')

@app.route('/')
def home():
    # Show the landing page when the user visits the root URL
    return render_template('landing_page.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract the 6 values from the HTML form
    try:
        features = [
            float(request.form['age']),
            float(request.form['sys_bp']),
            float(request.form['dia_bp']),
            float(request.form['blood_sugar']),
            float(request.form['body_temp']),
            float(request.form['heart_rate'])
        ]
        
        # Predict using the model (expects a 2D array, so we wrap features in [])
        prediction = model.predict([features])[0]
        
        # Pass the result back to the landing page
        return render_template('landing_page.html', prediction_text=f"{prediction}")
        
    except Exception as e:
        return render_template('landing_page.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    # Run the app locally
    app.run(debug=True)