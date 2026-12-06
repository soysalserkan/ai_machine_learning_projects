
import sys
sys.path.insert(0, r"D:\PythonPackages")

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# Veri seti
iris = load_iris()
X = iris.data
y = iris.target

# Eğitim ve test verileri
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Algoritmalar
models = {
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    )
}

print("MODEL KARSILASTIRMA SONUCLARI")
print("-" * 45)

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5)

    print(
        f"{name:22} | "
        f"Ortalama Basari: {scores.mean() * 100:.2f}%"
    )
