import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

X_train = pd.read_csv("X_train.csv").values
X_test = pd.read_csv("X_test.csv").values
y_train = pd.read_csv("y_train.csv").values.ravel()
y_test = pd.read_csv("y_test.csv").values.ravel()

def compute_purity(X, y, k=10):
    purity = np.zeros(len(X))
    for i in range(len(X)):
        dists = np.linalg.norm(X - X[i], axis=1)
        idx = np.argsort(dists)[1:k+1]
        purity[i] = np.mean(y[idx] == y[i])
    return purity

purity_weights = compute_purity(X_train, y_train)

def fuzzy_weighted_knn(
    X_train, y_train, X_test, purity,
    k=15, m=2
):
    preds = []
    probs = []

    for x in X_test:
        dists = np.linalg.norm(X_train - x, axis=1)
        idx = np.argsort(dists)[:k]

        selected_dists = dists[idx]
        selected_labels = y_train[idx]
        selected_purity = purity[idx]

        dist_weight = 1 / (selected_dists + 1e-6)
        dist_weight = dist_weight ** (2 / (m - 1))

        weights = dist_weight * selected_purity

        yes_score = np.sum(weights[selected_labels == 1])
        no_score = np.sum(weights[selected_labels == 0])

        prob_yes = yes_score / (yes_score + no_score + 1e-6)

        probs.append(prob_yes)
        preds.append(1 if prob_yes >= 0.5 else 0)

    return np.array(preds), np.array(probs)

y_pred, y_prob = fuzzy_weighted_knn(
    X_train, y_train, X_test, purity_weights
)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

print("\nMetrics")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC   : {roc_auc_score(y_test, y_prob):.4f}")
