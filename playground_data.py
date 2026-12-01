import pandas as pd
import torch


df = pd.read_csv("data/raw/delaney-processed.csv")
#print(df.shape)
#print(df.columns.tolist())

TARGET = "measured log solubility in mols per litre"

FEATURES = ["Molecular Weight", "Number of H-Bond Donors", "Number of Rings",
            "Number of Rotatable Bonds", "Polar Surface Area"]

#print(df[FEATURES].head(3))
#print(df[TARGET].head(3))
#print("--------------------------------------------------------")

X_np = df[FEATURES].values
y_np = df[[TARGET]].values

X = torch.tensor(X_np, dtype=torch.float32)
y = torch.tensor(y_np, dtype=torch.float32)

# print(X.shape, X.dtype, y.shape)
# print(X[:3])
# print(y[:3])

n = len(df)
perm = torch.randperm(n)
n_train = int(0.8 * n)
train_idx = perm[:n_train]
val_idx = perm[n_train:]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

print(X_train.shape, y_train.shape, X_val.shape, y_val.shape)
print(df["Compound ID"][val_idx[:3].tolist()].tolist())

print("--------------------------------------------------------")
mean = X_train.mean(dim=0)
std = X_train.std(dim=0)

Xs_train = (X_train - mean) / std
Xs_val = (X_val - mean) / std

print(X_train[:2])
print(Xs_train[:2])

# print(n_train, len(train_idx), len(val_idx))
# print(f"Training indices: {train_idx[:5]}")
# print(f"Validation indices: {val_idx[:5]}")

# perm = [4, 1, 7, 5, 3, 9, 0, 8, 6, 2]
# n_train = int(0.8 * 10)
# print(perm[:n_train], perm[n_train:])


#numbers = df.drop(columns=["Compound ID", "smiles"])
#print(numbers.corr()[TARGET].round(2))