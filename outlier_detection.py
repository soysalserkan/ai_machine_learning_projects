
import sys
sys.path.insert(0, r"D:\PythonPackages")

import pandas as pd

# 1. Ornek maas veri seti
data = {
    "Maas": [
        20000, 22000, 25000, 27000,
        30000, 32000, 35000, 38000,
        40000, 500000
    ]
}

df = pd.DataFrame(data)

print("MAAS VERILERI")
print(df)

# 2. Q1 ve Q3 hesaplama
Q1 = df["Maas"].quantile(0.25)
Q3 = df["Maas"].quantile(0.75)

# 3. IQR hesaplama
IQR = Q3 - Q1

# 4. Alt ve ust sinirlar
alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

print("\nIQR ANALIZI")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Alt sinir:", alt_sinir)
print("Ust sinir:", ust_sinir)

# 5. Aykiri degerleri bul
aykiri = df[
    (df["Maas"] < alt_sinir) |
    (df["Maas"] > ust_sinir)
]

print("\nAYKIRI DEGERLER")
print(aykiri)

# 6. Aykiri olmayan degerler
normal = df[
    (df["Maas"] >= alt_sinir) &
    (df["Maas"] <= ust_sinir)
]

print("\nNORMAL DEGERLER")
print(normal)
