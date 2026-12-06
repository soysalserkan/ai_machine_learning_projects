
import sys
sys.path.insert(0, r"D:\PythonPackages")

import pandas as pd
import numpy as np

# 1. Ornek veri seti
data = {
    "Maas": [
        20000, 22000, 25000, 27000,
        30000, 32000, 35000, 38000,
        40000, 500000
    ]
}

df = pd.DataFrame(data)

print("ORIJINAL VERI")
print(df)

# 2. IQR hesaplama
Q1 = df["Maas"].quantile(0.25)
Q3 = df["Maas"].quantile(0.75)
IQR = Q3 - Q1

alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

# 3. YONTEM 1: REMOVAL
df_removal = df[
    (df["Maas"] >= alt_sinir) &
    (df["Maas"] <= ust_sinir)
].copy()

print("\n1. REMOVAL - AYKIRI DEGER SILINDI")
print(df_removal)

# 4. YONTEM 2: CAPPING
df_capping = df.copy()

df_capping["Maas"] = df_capping["Maas"].clip(
    lower=alt_sinir,
    upper=ust_sinir
)

print("\n2. CAPPING - DEGER SINIRLANDIRILDI")
print(df_capping)

# 5. YONTEM 3: LOG TRANSFORMATION
df_log = df.copy()

df_log["Maas"] = np.log1p(df_log["Maas"])

print("\n3. LOG TRANSFORMATION")
print(df_log)

# 6. Karsilastirma
print("\nKARSILASTIRMA")
print("Orijinal gozlem sayisi:", len(df))
print("Removal gozlem sayisi:", len(df_removal))
print("Capping gozlem sayisi:", len(df_capping))
print("Log gozlem sayisi:", len(df_log))
