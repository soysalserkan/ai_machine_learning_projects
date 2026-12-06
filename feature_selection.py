
import sys
sys.path.insert(0, r"D:\PythonPackages")

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier

# Veri seti
iris = load_iris()
X = iris.data
y = iris.target

feature_names = iris.feature_names

# Eğitim ve test verileri
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# En iyi 2 özelliği seç
selector = SelectKBest(score_func=f_classif, k=2)
selector.fit(X_train, y_train)

print("OZELLIK PUANLARI")
print("-" * 35)

for name, score in zip(feature_names, selector.scores_):
    print(f"{name:22} | {score:.2f}")

selected_features = selector.get_support()

print("\nSECILEN OZELLIKLER")
for name, selected in zip(feature_names, selected_features):
    if selected:
        print(name)

# 4 özellik ile model
model_all = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# 2 özellik ile model
model_selected = make_pipeline(
    StandardScaler(),
    SelectKBest(score_func=f_classif, k=2),
    KNeighborsClassifier(n_neighbors=5)
)

# 5 katlı çapraz doğrulama
scores_all = cross_val_score(
    model_all, X_train, y_train, cv=5
)

scores_selected = cross_val_score(
    model_selected, X_train, y_train, cv=5
)

print("\nMODEL KARSILASTIRMASI")
print("-" * 35)

print(f"4 ozellik ile: {scores_all.mean()*100:.2f}%")
print(f"2 ozellik ile: {scores_selected.mean()*100:.2f}%")
