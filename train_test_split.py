
import sys
sys.path.insert(0, r"D:\PythonPackages")

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Iris veri setini yukle
iris = load_iris()

X = iris.data
y = iris.target

print("Toplam veri sayisi:", len(X))

# Verileri egitim ve test olarak ayir
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nEgitim verisi sayisi:", len(X_train))
print("Test verisi sayisi:", len(X_test))

print("\nEgitim hedef degerleri:", len(y_train))
print("Test hedef degerleri:", len(y_test))

print("\nEgitim sinif dagilimi:")
print(iris.target_names)
print(__import__("numpy").bincount(y_train))

print("\nTest sinif dagilimi:")
print(__import__("numpy").bincount(y_test))
