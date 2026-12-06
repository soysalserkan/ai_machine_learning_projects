
import sys
sys.path.insert(0, r"D:\PythonPackages")

from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Veri setini yükle
iris = load_iris()
X = iris.data
y = iris.target

# Model oluştur
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# 5-Fold Cross Validation
scores = cross_val_score(model, X, y, cv=5)

print("Tur sonuçları:")
for i, score in enumerate(scores, start=1):
    print(f"{i}. Tur: {score * 100:.2f}%")

print("\nOrtalama başarı:", scores.mean() * 100, "%")
