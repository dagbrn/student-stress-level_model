import pandas as pd

# baca dataset lama
df = pd.read_csv('dataset/expert_validation.csv')

# bobot CF pakar
cf = {
    'G1': 1.0,
    'G2': 1.0,
    'G3': 1.0,
    'G4': 0.6,
    'G5': 0.8,
    'G6': 0.6,
    'G7': 0.8,
    'G8': 0.8,
    'G9': 0.6,
    'G10': 0.6,
    'G11': 1.0,
    'G12': 0.6,
    'G13': 0.8
}

# transformasi gejala
for col in cf:
    df[col] = df[col] * cf[col]

# simpan hasil
df.to_csv("dataset/dataset_cfUser.csv", index=False)

print(df.head())