
import sys
sys.path.insert(0, r"D:\PythonPackages")

import pandas as pd
import numpy as np

# Örnek veri seti
data = {
    "Yas": [25, 30, np.nan, 40, 35, np.nan],
    "Maas": [30000, 40000, 35000, np.nan, 50000, 45000],
    "Sehir": ["Istanbul", "Ankara", "Istanbul", None, "Izmir", "Ankara"]
}

df = pd.DataFrame(data)

print("ORIJINAL VERI")
print(df)

print("\nEKSIK DEGER SAYILARI")
print(df.isnull().sum())

# Sayısal eksik değerleri ortalama ile doldur
df["Yas"] = df["Yas"].fillna(df["Yas"].mean())
df["Maas"] = df["Maas"].fillna(df["Maas"].mean())

# Kategorik eksik değeri mod ile doldur
df["Sehir"] = df["Sehir"].fillna(df["Sehir"].mode()[0])

print("\nEKSIK DEGERLER DOLDURULDU")
print(df)

print("\nSON EKSIK DEGER SAYILARI")
print(df.isnull().sum())
