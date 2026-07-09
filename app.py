from flask import Flask, request, render_template
import numpy as np
import pickle
import os

app = Flask(__name__)

# ---------------------------------------------------------
# 1. Load the Machine Learning Model
# (Dhyan rakhna ki tumhara model 'model' folder me 'model.pkl' naam se ho)
# ---------------------------------------------------------
MODEL_PATH = 'model/model.pkl'
try:
    with open(MODEL_PATH, 'rb') as file:
        rf_model = pickle.load(file)
except FileNotFoundError:
    rf_model = None
    print("⚠️ Warning: Model file not found! Please run 'train_model.py' first to generate 'model.pkl'.")

# ---------------------------------------------------------
# 2. Crop Extra Information Dictionary
# (Ye data frontend par tumhari profile ke upar dikhega)
# ---------------------------------------------------------
crop_dict_info = {
    'rice': {'fertilizer': 'Urea & NPK (15:15:15)', 'water': 'High (100-200 cm)', 'duration': '90-150 Days'},
    'maize': {'fertilizer': 'DAP & MOP', 'water': 'Medium (50-80 cm)', 'duration': '90-120 Days'},
    'jute': {'fertilizer': 'Nitrogenous Fertilizers', 'water': 'High (150-200 cm)', 'duration': '120-150 Days'},
    'cotton': {'fertilizer': 'NPK (10:26:26)', 'water': 'Medium (50-100 cm)', 'duration': '150-180 Days'},
    'coconut': {'fertilizer': 'Organic Manure & NPK', 'water': 'High (100-225 cm)', 'duration': 'Perennial (Year-round)'},
    'papaya': {'fertilizer': 'NPK (10:10:10)', 'water': 'Medium (60-80 cm)', 'duration': '9-14 Months'},
    'orange': {'fertilizer': 'Ammonium Sulphate', 'water': 'Medium (50-100 cm)', 'duration': 'Perennial'},
    'apple': {'fertilizer': 'Calcium Nitrate', 'water': 'Medium (100-125 cm)', 'duration': 'Perennial'},
    'muskmelon': {'fertilizer': 'NPK (19:19:19)', 'water': 'Low (30-40 cm)', 'duration': '80-100 Days'},
    'watermelon': {'fertilizer': 'NPK (19:19:19)', 'water': 'Low (40-60 cm)', 'duration': '80-95 Days'},
    'grapes': {'fertilizer': 'Potassium Sulphate', 'water': 'Low to Medium', 'duration': 'Perennial'},
    'mango': {'fertilizer': 'Organic Compost & NPK', 'water': 'Medium (75-100 cm)', 'duration': 'Perennial'},
    'banana': {'fertilizer': 'Urea & MOP', 'water': 'High (150-200 cm)', 'duration': '10-12 Months'},
    'pomegranate': {'fertilizer': 'NPK (10:26:26)', 'water': 'Low (20-40 cm)', 'duration': 'Perennial'},
    'lentil': {'fertilizer': 'SSP (Single Super Phosphate)', 'water': 'Low (30-40 cm)', 'duration': '110-120 Days'},
    'blackgram': {'fertilizer': 'DAP', 'water': 'Low (30-50 cm)', 'duration': '70-90 Days'},
    'mungbean': {'fertilizer': 'DAP', 'water': 'Low (30-40 cm)', 'duration': '60-70 Days'},
    'mothbeans': {'fertilizer': 'Low Requirement', 'water': 'Very Low (20-30 cm)', 'duration': '70-90 Days'},
    'pigeonpeas': {'fertilizer': 'DAP & Zinc', 'water': 'Low to Medium (60-80 cm)', 'duration': '120-180 Days'},
    'kidneybeans': {'fertilizer': 'NPK & Manure', 'water': 'Medium (40-50 cm)', 'duration': '90-120 Days'},
    'chickpea': {'fertilizer': 'DAP', 'water': 'Low (30-40 cm)', 'duration': '100-110 Days'},
    'coffee': {'fertilizer': 'NPK (15:15:15)', 'water': 'High (150-200 cm)', 'duration': 'Perennial'}
}

# ---------------------------------------------------------
# 3. Routes
# ---------------------------------------------------------
@app.route('/')
def home():
    # Frontend ka HTML load karega
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Form se saari values lena
        try:
            n = float(request.form['nitrogen'])
            p = float(request.form['phosphorus'])
            k = float(request.form['potassium'])
            temp = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            # Inputs ko array me daalna prediction ke liye
            input_features = np.array([[n, p, k, temp, humidity, ph, rainfall]])

            if rf_model is not None:
                # Model se predict karwana
                prediction_result = rf_model.predict(input_features)[0]
                
                # Format string (lowercase karke match karne ke liye)
                predicted_crop = str(prediction_result).lower().strip()
                
                # Dictionary se details nikalna (Agar crop list me nahi hai toh default message)
                crop_details = crop_dict_info.get(predicted_crop, {
                    'fertilizer': 'Consult Local Agri-Expert',
                    'water': 'Standard Requirement',
                    'duration': 'Standard Season'
                })

                return render_template('index.html', 
                                       prediction=predicted_crop.capitalize(),
                                       fertilizer=crop_details['fertilizer'],
                                       water=crop_details['water'],
                                       duration=crop_details['duration'])
            else:
                return render_template('index.html', 
                                       prediction="⚠️ Error: Model not trained yet!",
                                       fertilizer="N/A", water="N/A", duration="N/A")

        except Exception as e:
            return render_template('index.html', 
                                   prediction=f"⚠️ Error: Please enter valid numbers. ({e})",
                                   fertilizer="N/A", water="N/A", duration="N/A")

if __name__ == '__main__':
    app.run(debug=True)