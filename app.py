from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# Define paths to where the model and vectorizer were saved
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), 'model', 'vectorizer.pkl')

# Global variables for model and vectorizer
model = None
vectorizer = None

try:
    # Load the trained model and vectorizer from the pickle files
    with open(MODEL_PATH, 'rb') as model_file:
        model = pickle.load(model_file)
        
    with open(VECTORIZER_PATH, 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
        
    print("Model and vectorizer loaded successfully.")
except FileNotFoundError:
    print("Warning: Model or vectorizer not found. Please run the model training script first.")
except Exception as e:
    print(f"Error loading model or vectorizer: {e}")

@app.route('/')
def home():
    # Show the main HTML page
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Ensure the model is loaded before predicting
    if model is None or vectorizer is None:
        return render_template('index.html', 
                               error="Model is not trained. Please train the model and generate the pickle files first.")
    
    if request.method == 'POST':
        # Get the text input from the HTML form (name='news_text')
        news_text = request.form.get('news_text', '')
        
        # Validate that the user actually entered something
        if not news_text.strip():
            return render_template('index.html', error="Please enter some text to analyze.")
        
        try:
            # Step 1: Vectorize the input text using the loaded TF-IDF vectorizer
            vectorized_text = vectorizer.transform([news_text])
            
            # Step 2: Make the prediction using the loaded Logistic Regression model
            # The new model outputs 1 for REAL and 0 for FAKE
            raw_prediction = model.predict(vectorized_text)[0]
            prediction = "REAL" if raw_prediction == 1 else "FAKE"
            
            # Render the template and pass the prediction back to be displayed
            return render_template('index.html', prediction=prediction, original_text=news_text)
        except Exception as e:
            return render_template('index.html', error=f"An error occurred during prediction: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
