import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, precision_recall_curve, auc,
    roc_auc_score, matthews_corrcoef
)

os.makedirs("figures", exist_ok=True)

# loading data
train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")
test_df = pd.read_csv("data/test.csv")

assert train_df.columns.equals(val_df.columns)
assert train_df.columns.equals(test_df.columns)

X_train = train_df.to_numpy(dtype=float)  # benign
X_val = val_df.to_numpy(dtype=float)      # benign
X_test = test_df.to_numpy(dtype=float)    # benign + attacks

names = pd.read_csv("data/test_labels.csv").iloc[:, 0].astype(str).str.strip()
y_test = (names != "BENIGN").astype(int).values

assert len(X_test) == len(y_test), "Test rows and labels do not match"
for name, X in [("train", X_train), ("validation", X_val), ("test", X_test)]:
    assert np.isfinite(X).all(), f"{name} contains NaN or infinity"

# train with benign 
model = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train)

def score(X):
    return -model.score_samples(X)  

# threshold from benign 
threshold = np.percentile(score(X_val), 95)
scores = score(X_test)
y_pred = (scores > threshold).astype(int)

# metrics
report = classification_report(
    y_test, y_pred,
    target_names=["benign", "attack"],
    digits=4,
    zero_division=0
)

recall_per_type = (
    pd.DataFrame({"attack": names.values, "flagged": y_pred})
    .query("attack != 'BENIGN'")
    .groupby("attack")["flagged"]
    .mean()
    .sort_values(ascending=False)
    .rename("detection rate")
)

p, r, _ = precision_recall_curve(y_test, scores)
pr_auc = auc(r, p)
roc = roc_auc_score(y_test, scores)
mcc = matthews_corrcoef(y_test, y_pred)

print(report)
print(recall_per_type)
print(f"Threshold: {threshold:.6f}")
print(f"PR-AUC: {pr_auc:.4f}   ROC-AUC: {roc:.4f}   MCC: {mcc:.4f}")

# save metrics and scores
with open("isolation_forest_results.txt", "w") as f:
    f.write(
        f"threshold: {threshold}\n"
        f"PR-AUC: {pr_auc:.4f}\n"
        f"ROC-AUC: {roc:.4f}\n"
        f"MCC: {mcc:.4f}\n\n"
    )
    f.write(report + "\n" + recall_per_type.to_string())

np.save("isolation_forest_scores.npy", scores)
np.savetxt("isolation_forest_scores.csv", scores, delimiter=",", fmt="%.6f")
np.savetxt("isolation_forest_pred.csv", y_pred, delimiter=",", fmt="%d")

# figure 1: anomaly score distribution
plt.hist(scores[y_test == 0], 60, alpha=.6, label="benign")
plt.hist(scores[y_test == 1], 60, alpha=.6, label="attack")
plt.axvline(threshold, color="red", ls="--")
plt.yscale("log")
plt.legend()
plt.title("Isolation Forest anomaly scores")
plt.xlabel("anomaly score")
plt.ylabel("number of flows")
plt.tight_layout()
plt.savefig("figures/isolation_forest_hist.png")
plt.close()

# figure 2: precision-recall curve
plt.plot(r, p)
plt.xlabel("recall")
plt.ylabel("precision")
plt.title(f"Isolation Forest PR curve (AUC={pr_auc:.3f})")
plt.tight_layout()
plt.savefig("figures/isolation_forest_pr.png")
plt.close()