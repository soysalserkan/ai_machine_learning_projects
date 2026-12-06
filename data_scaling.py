
import sys
sys.path.insert(0, r"D:\PythonPackages")

import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Ornek veri seti
data = {
    "Yas": [20, 30, 40, 50, 60],
    "Maas": [20000, 35000, 50000, 75000, 100000]
}

df = pd.DataFrame(data)

print("ORIJINAL VERI")
print(df)

# 1. StandardScaler
standard_scaler = StandardScaler()
standard_data = standard_scaler.fit_transform(df)

df_standard = pd.DataFrame(
    standard_data,
    columns=df.columns
)

print("\nSTANDARD SCALER")
print(df_standard.round(3))

# 2. MinMaxScaler
minmax_scaler = MinMaxScaler()
minmax_data = minmax_scaler.fit_transform(df)

df_minmax = pd.DataFrame(
    minmax_data,
    columns=df.columns
)

print("\nMINMAX SCALER")
print(df_minmax.round(3))
