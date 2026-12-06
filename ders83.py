
import sys
sys.path.insert(0, r"D:\PythonPackages")

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# Gerçek sınıflar
y_true = [0, 0, 0, 1, 1, 1, 0, 1, 0, 1]

# Modelin pozitif sınıfa ait olasılık tahminleri
y_scores = [0.10, 0.20, 0.30, 0.80, 0.90,
            0.70, 0.40, 0.85, 0.15, 0.65]

# ROC değerleri
fpr, tpr, thresholds = roc_curve(y_true, y_scores)

# AUC hesaplama
auc = roc_auc_score(y_true, y_scores)

print("AUC:", auc)

# ROC grafiği
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Model")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
