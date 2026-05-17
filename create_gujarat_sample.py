import pandas as pd
import numpy as np

# Create realistic Gujarat soil dataset (100+ samples for proper ML training)
np.random.seed(42)

crops = ['Cotton', 'Groundnut', 'Millet', 'Pulses', 'Wheat', 'Rice']
n_per_crop = 20

data = {
    'N': [],
    'P': [],
    'K': [],
    'pH': [],
    'Temperature': [],
    'Humidity': [],
    'Rainfall': [],
    'Crop_Type': [],
}

# Create crop-specific patterns
crop_patterns = {
    'Cotton': {'N': (50, 65), 'P': (25, 35), 'K': (60, 75), 'pH': (7.0, 7.5), 'Temp': (26, 30), 'Humidity': (55, 65), 'Rain': (100, 150)},
    'Groundnut': {'N': (45, 60), 'P': (20, 30), 'K': (50, 65), 'pH': (6.5, 7.2), 'Temp': (25, 28), 'Humidity': (50, 60), 'Rain': (60, 120)},
    'Millet': {'N': (40, 55), 'P': (15, 25), 'K': (45, 60), 'pH': (6.0, 7.0), 'Temp': (24, 27), 'Humidity': (45, 55), 'Rain': (40, 100)},
    'Pulses': {'N': (35, 50), 'P': (18, 28), 'K': (40, 55), 'pH': (6.5, 7.3), 'Temp': (22, 26), 'Humidity': (50, 65), 'Rain': (50, 110)},
    'Wheat': {'N': (55, 70), 'P': (20, 30), 'K': (40, 55), 'pH': (6.8, 7.5), 'Temp': (15, 20), 'Humidity': (40, 55), 'Rain': (40, 80)},
    'Rice': {'N': (60, 75), 'P': (25, 35), 'K': (50, 70), 'pH': (6.5, 7.2), 'Temp': (24, 28), 'Humidity': (60, 75), 'Rain': (120, 200)},
}

for crop in crops:
    pattern = crop_patterns[crop]
    for _ in range(n_per_crop):
        data['N'].append(np.random.uniform(*pattern['N']))
        data['P'].append(np.random.uniform(*pattern['P']))
        data['K'].append(np.random.uniform(*pattern['K']))
        data['pH'].append(np.random.uniform(*pattern['pH']))
        data['Temperature'].append(np.random.uniform(*pattern['Temp']))
        data['Humidity'].append(np.random.uniform(*pattern['Humidity']))
        data['Rainfall'].append(np.random.uniform(*pattern['Rain']))
        data['Crop_Type'].append(crop)

df = pd.DataFrame(data)
df.to_excel('data/DATA_SET_WITH_CROP_TYPE.xlsx', index=False)
print(f"✅ Created realistic Gujarat dataset: data/DATA_SET_WITH_CROP_TYPE.xlsx ({len(df)} rows)")
print("\nDataset Summary:")
print(df.groupby('Crop_Type').size())
print("\nFirst 10 rows:")
print(df.head(10))
