import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Load cleaned data 
df = pd.read_csv(DATA_DIR / "cleaned_wednesday.csv")
df.columns = df.columns.str.strip()
df["Label"] = df["Label"].str.strip()
df = df.drop(columns=["Flow ID", "Source IP", "Destination IP", "Timestamp"], errors="ignore")

# Split benign traffic 60 / 20 / 20
benign = df[df["Label"] == "BENIGN"]
attacks = df[df["Label"] != "BENIGN"]

train, rest = train_test_split(benign, test_size=0.40, random_state=42)
val, test_benign = train_test_split(rest, test_size=0.50, random_state=42)

# Test on 20% of each attack type 
test_attacks = []
for label, group in attacks.groupby("Label"):
    if len(group) <= 20:
        test_attacks.append(group)
    else:
        test_attacks.append(group.sample(frac=0.20, random_state=42))

test = pd.concat([test_benign] + test_attacks).sample(frac=1, random_state=42)

# Separate features from labels
X_train = train.drop(columns="Label")
X_val = val.drop(columns="Label")
X_test = test.drop(columns="Label")
y_test = test["Label"].reset_index(drop=True)

# Drop empty columns
empty = X_train.columns[X_train.isna().all()]
X_train = X_train.drop(columns=empty)
X_val = X_val.drop(columns=empty)
X_test = X_test.drop(columns=empty)


medians = X_train.median()
X_train = X_train.fillna(medians)
X_val = X_val.fillna(medians)
X_test = X_test.fillna(medians)

# Scaler
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_val = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

print("Missing values left:", X_train.isna().sum().sum(), X_val.isna().sum().sum(), X_test.isna().sum().sum())

X_train.to_csv(DATA_DIR / "train.csv", index=False)
X_val.to_csv(DATA_DIR / "validation.csv", index=False)
X_test.to_csv(DATA_DIR / "test.csv", index=False)
y_test.to_csv(DATA_DIR / "test_labels.csv", index=False)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)
print(y_test.value_counts())