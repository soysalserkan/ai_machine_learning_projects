
import sys
sys.path.insert(0, r"D:\PythonPackages")

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# Örnek veri seti
data = {
    "Sehir": [
        "Istanbul",
        "Ankara",
        "Izmir",
        "Istanbul",
        "Ankara"
    ]
}

df = pd.DataFrame(data)

print("ORIJINAL VERI")
print(df)

# 1. LABEL ENCODING
label_encoder = LabelEncoder()

df["Sehir_Label"] = label_encoder.fit_transform(df["Sehir"])

print("\nLABEL ENCODING")
print(df)

# 2. ONE-HOT ENCODING
onehot_encoder = OneHotEncoder(sparse_output=False)

encoded_data = onehot_encoder.fit_transform(df[["Sehir"]])

encoded_columns = onehot_encoder.get_feature_names_out(["Sehir"])

df_onehot = pd.DataFrame(
    encoded_data,
    columns=encoded_columns
)

print("\nONE-HOT ENCODING")
print(df_onehot)

# Kategorik ve sayısal verileri birleştirme
print("\nBIRLESTIRILMIS VERI")
print(pd.concat([df[["Sehir"]], df_onehot], axis=1))
