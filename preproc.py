import numpy as np
import pandas as pd

from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "wednesdaydata.csv")

# removing stray spaces
df.columns = df.columns.str.strip()

# Drop rows with no label
df = df.dropna(subset=["Label"])

# Drop the duplicate header-length column
if "Fwd Header Length.1" in df.columns:
    df = df.drop(columns=["Fwd Header Length.1"])

# Convert every feature to a number (bad values become NaN)
features = [c for c in df.columns if c != "Label"]
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Replace infinity with NaN
df[features] = df[features].replace([np.inf, -np.inf], np.nan)

# Remove exact duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

# Keep NaNs for now. will change after the train/val/test split,
df.to_csv(DATA_DIR / "cleaned_wednesday.csv", index=False)

print(df.shape)
print(df["Label"].value_counts())
print("Number of columns:", df.shape[1])
#print(df.columns.tolist())

print(df.head())