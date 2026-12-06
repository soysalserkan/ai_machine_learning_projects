
import sys
sys.path.insert(0, r"D:\PythonPackages")

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Veri setini yukle
iris = load_iris()

X = iris.data
y = iris.target

# 2. Egitim ve test verilerini ayir
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Verileri olceklendir
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. KNN modelini olustur
model = KNeighborsClassifier(n_neighbors=5)

# 5. Modeli egit
model.fit(X_train, y_train)

# 6. Tahmin yap
tahminler = model.predict(X_test)

# 7. Gercek ve tahmin edilen degerleri goster
print("Gercek degerler:")
print(y_test)

print("\nTahmin edilen degerler:")
print(tahminler)

# 8. Model basarisini hesapla
accuracy = accuracy_score(y_test, tahminler)

print("\nModel basarisi:", accuracy * 100, "%")
