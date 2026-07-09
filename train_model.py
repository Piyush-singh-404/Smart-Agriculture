import os
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier

# 1. Folder check karna ki 'model' folder exist karta hai ya nahi
if not os.path.exists('model'):
    os.makedirs('model')

print("⏳ Data load ho raha hai...")
# 2. Dataset load karna (Aapke folder me 'Crop_recommendation.csv' hai)
data = pd.read_csv('Crop_recommendation.csv')

# Features aur Target split
X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = data['label']

print("🏋️ Model train ho raha hai... Please wait...")
# 3. Model initializing aur training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 4. Model ko sahi folder aur sahi naam se save karna
MODEL_PATH = 'model/model.pkl'
with open(MODEL_PATH, 'wb') as file:
    pickle.load = pickle.dump(model, file)

print(f"✅ Shabaash! Model perfectly train ho gaya hai aur '{MODEL_PATH}' par save ho chuka hai.")