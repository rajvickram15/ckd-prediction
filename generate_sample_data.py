"""
Generate a small synthetic CKD-like CSV for quick testing.
Saves `sample_ckd.csv` in the same folder.
"""
import pandas as pd
import numpy as np
import os

OUT = os.path.join(os.path.dirname(__file__), 'sample_ckd.csv')

np.random.seed(0)
N = 300

# numeric features
age = np.random.randint(18, 85, size=N)
blood_pressure = np.random.randint(60, 180, size=N)
sg = np.random.choice([1.005, 1.010, 1.015, 1.020, 1.025], size=N)
al = np.random.choice([0, 1, 2, 3], size=N)
su = np.random.choice([0, 1, 2, 3], size=N)

# categorical
rbc = np.random.choice(['normal', 'abnormal'], size=N, p=[0.85, 0.15])
pc = np.random.choice(['present', 'notpresent'], size=N, p=[0.2, 0.8])

# target: create some weak correlation
risk_score = (age > 60).astype(int) + (blood_pressure > 140).astype(int) + (al >= 2).astype(int) + (rbc=='abnormal').astype(int)
prob = 1/(1+np.exp(- (risk_score - 1.5)))
ckd = (np.random.rand(N) < prob).astype(int)

df = pd.DataFrame({
    'age': age,
    'blood_pressure': blood_pressure,
    'specific_gravity': sg,
    'albumin': al,
    'sugar': su,
    'red_blood_cells': rbc,
    'pus_cell': pc,
    'target': ckd
})

# introduce some missingness
for col in ['age', 'blood_pressure', 'albumin']:
    mask = np.random.rand(N) < 0.05
    df.loc[mask, col] = np.nan

print(f"Writing sample data to: {OUT}")
df.to_csv(OUT, index=False)
print('Done')
