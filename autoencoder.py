import os, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, precision_recall_curve, auc,
                             roc_auc_score, matthews_corrcoef)

# reproducible runs
np.random.seed(42); tf.random.set_seed(42); random.seed(42)
os.makedirs("figures", exist_ok=True)

# load data (already split + scaled)
X_train = np.nan_to_num(pd.read_csv("data/train.csv").values)        # benign
X_val   = np.nan_to_num(pd.read_csv("data/validation.csv").values)   # benign
X_test  = np.nan_to_num(pd.read_csv("data/test.csv").values)         # benign + attacks
names   = pd.read_csv("data/test_labels.csv").iloc[:, 0]             # attack names
y_test  = (names != "BENIGN").astype(int).values                    # 1 = attack

# autoencoder (77 -> 8 -> 77)
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dense(8,  activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(X_train.shape[1], activation="linear"),
])
model.compile(optimizer="adam", loss="mse")

# train on benign only
hist = model.fit(X_train, X_train, validation_data=(X_val, X_val),
                 epochs=50, batch_size=256,
                 callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

# anomaly score = reconstruction error
err = lambda X: np.mean((X - model.predict(X, verbose=0)) ** 2, axis=1)

# threshold from benign validation, then predict
threshold = np.percentile(err(X_val), 95)
scores = err(X_test)
y_pred = (scores > threshold).astype(int)

# metrics
report = classification_report(y_test, y_pred, target_names=["benign", "attack"], digits=4)
recall_per_type = (pd.DataFrame({"a": names.values, "f": y_pred})
                   .query("a != 'BENIGN'").groupby("a")["f"].mean().sort_values(ascending=False))
p, r, _ = precision_recall_curve(y_test, scores)
pr_auc = auc(r, p)
roc = roc_auc_score(y_test, scores)
mcc = matthews_corrcoef(y_test, y_pred)

print(report)
print(recall_per_type)
print(f"PR-AUC: {pr_auc:.4f}   ROC-AUC: {roc:.4f}   MCC: {mcc:.4f}")

# save metrics + scores
with open("autoencoder_results.txt", "w") as f:
    f.write(f"threshold: {threshold}\nPR-AUC: {pr_auc:.4f}\nROC-AUC: {roc:.4f}\nMCC: {mcc:.4f}\n\n")
    f.write(report + "\n" + recall_per_type.to_string())
np.savetxt("autoencoder_scores.csv", scores, delimiter=",", fmt="%.6f")
np.savetxt("y_test.csv", y_test, delimiter=",", fmt="%d")
np.savetxt("autoencoder_pred.csv", y_pred, delimiter=",", fmt="%d")

# figure 1: training loss
plt.plot(hist.history["loss"], label="train"); plt.plot(hist.history["val_loss"], label="val")
plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.title("Autoencoder training loss")
plt.savefig("figures/autoencoder_loss.png", dpi=150, bbox_inches="tight"); plt.close()

# figure 2: reconstruction error (benign vs attack), zoomed past the 2 benign outliers
bins = np.linspace(0, 12, 61)
plt.hist(scores[y_test==0], bins, alpha=.6, label="benign")
plt.hist(scores[y_test==1], bins, alpha=.6, label="attack")
plt.axvline(threshold, color="red", ls="--", label="threshold")
plt.yscale("log"); plt.xlabel("reconstruction error"); plt.ylabel("number of flows")
plt.title("Autoencoder reconstruction error"); plt.legend()
plt.savefig("figures/autoencoder_hist.png", dpi=150, bbox_inches="tight"); plt.close()

# figure 3: precision-recall curve
plt.plot(r, p); plt.xlabel("recall"); plt.ylabel("precision")
plt.title(f"Autoencoder PR curve (AUC={pr_auc:.3f})")
plt.savefig("figures/autoencoder_pr.png", dpi=150, bbox_inches="tight"); plt.close()