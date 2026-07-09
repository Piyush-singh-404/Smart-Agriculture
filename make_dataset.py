import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 2000  # Data badha diya taaki training perfect ho

data = {
    'N': np.random.randint(10, 100, n_samples),
    'P': np.random.randint(10, 80, n_samples),
    'K': np.random.randint(10, 80, n_samples),
    'temperature': np.random.uniform(15, 40, n_samples),
    'humidity': np.random.uniform(30, 95, n_samples),
    'ph': np.random.uniform(4.5, 8.5, n_samples),
    'rainfall': np.random.uniform(30, 300, n_samples)
}

df = pd.DataFrame(data)

def assign_crop(row):
    if row['rainfall'] > 180 and row['N'] > 60: return 'rice'
    elif row['temperature'] > 30 and row['humidity'] < 55: return 'maize'
    elif row['ph'] < 5.8 and row['K'] > 45: return 'mango'
    elif row['humidity'] > 80 and row['rainfall'] < 110: return 'banana'
    else: return 'cotton'

df['label'] = df.apply(assign_crop, axis=1)
df.to_csv('Crop_recommendation.csv', index=False)
print("? Naya Bada Dataset successfully ban gaya hai!")
