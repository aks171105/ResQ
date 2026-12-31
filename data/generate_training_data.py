"""
FloodSense AI - Training Data Generator
Generates 5000 labeled samples covering all sensor combinations.
Labels: 0=safe, 1=flood, 2=landslide, 3=both
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

def generate_dataset(n=N):
    rows = []

    # === SAFE CONDITIONS (label=0) ===
    n0 = n // 4
    for _ in range(n0):
        rain   = np.random.randint(500, 1023)   # dry
        soil   = np.random.randint(400, 1023)   # dry soil
        dist   = np.random.uniform(30, 200)     # water far
        temp   = np.random.uniform(15, 34)      # normal temp
        hum    = np.random.uniform(20, 75)      # normal humidity
        rise_v = np.random.uniform(0, 0.5)      # no rise
        rows.append([rain, soil, dist, temp, hum, rise_v, 0])

    # === FLOOD ONLY (label=1) ===
    n1 = n // 4
    for _ in range(n1):
        rain   = np.random.randint(0, 400)      # heavy rain
        soil   = np.random.randint(350, 800)    # soil OK (not saturated)
        dist   = np.random.uniform(2, 20)       # water close
        temp   = np.random.uniform(15, 38)
        hum    = np.random.uniform(70, 100)     # humid
        rise_v = np.random.uniform(1, 15)       # rising fast
        rows.append([rain, soil, dist, temp, hum, rise_v, 1])

    # === LANDSLIDE ONLY (label=2) ===
    n2 = n // 4
    for _ in range(n2):
        rain   = np.random.randint(100, 450)    # moderate-heavy rain
        soil   = np.random.randint(0, 350)      # saturated soil
        dist   = np.random.uniform(25, 150)     # water level OK
        temp   = np.random.uniform(30, 50)      # hot
        hum    = np.random.uniform(78, 100)     # very humid
        rise_v = np.random.uniform(0, 2)        # slow rise
        rows.append([rain, soil, dist, temp, hum, rise_v, 2])

    # === BOTH FLOOD + LANDSLIDE (label=3) ===
    n3 = n - n0 - n1 - n2
    for _ in range(n3):
        rain   = np.random.randint(0, 250)      # very heavy rain
        soil   = np.random.randint(0, 250)      # very saturated
        dist   = np.random.uniform(2, 15)       # critical water level
        temp   = np.random.uniform(28, 50)      # hot
        hum    = np.random.uniform(85, 100)     # extreme humidity
        rise_v = np.random.uniform(3, 20)       # fast rise
        rows.append([rain, soil, dist, temp, hum, rise_v, 3])

    df = pd.DataFrame(rows, columns=[
        'rain_raw', 'soil_raw', 'water_dist_cm',
        'temperature_c', 'humidity_pct',
        'water_rise_velocity', 'label'
    ])

    # Add noise for realism
    df['rain_raw']     = (df['rain_raw']     + np.random.normal(0, 15, n)).clip(0, 1023).astype(int)
    df['soil_raw']     = (df['soil_raw']     + np.random.normal(0, 15, n)).clip(0, 1023).astype(int)
    df['water_dist_cm']= (df['water_dist_cm']+ np.random.normal(0, 1,  n)).clip(2, 200)
    df['temperature_c']= (df['temperature_c']+ np.random.normal(0, 0.5,n)).clip(5, 55)
    df['humidity_pct'] = (df['humidity_pct'] + np.random.normal(0, 1,  n)).clip(0, 100)
    df['water_rise_velocity'] = df['water_rise_velocity'].clip(0, 25)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

if __name__ == '__main__':
    df = generate_dataset()
    df.to_csv('training_data.csv', index=False)
    print(f"Generated {len(df)} samples")
    print(df['label'].value_counts().sort_index())
    print(df.describe())