import pandas as pd
import torch
from torch import nn

FEATURES = ["Molecular Weight", "Number of H-Bond Donors", "Number of Rings",
            "Number of Rotatable Bonds", "Polar Surface Area"]
TARGET = "measured log solubility in mols per litre"
ESOL = "ESOL predicted log solubility in mols per litre"

# 1. Data -> tensors
df = pd.read_csv("data/raw/delaney-processed.csv")
X = torch.tensor(df[FEATURES].values, dtype=torch.float32)
y = torch.tensor(df[[TARGET]].values, dtype=torch.float32)
print(X.shape, y.shape)

# 2. Random 80/20 split with a fixed seed
torch.manual_seed(0)
perm = torch.randperm(len(df))
n_train = int(0.8 * len(df))
train_idx, val_idx = perm[:n_train], perm[n_train:]
X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

# 3. Standardise with statistics from the training set only
mean, std = X_train.mean(dim=0), X_train.std(dim=0)
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std

# 4. Model, loss, optimiser
model = nn.Linear(len(FEATURES), 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# 5. Training loop, with a validation check every 100 epochs
for epoch in range(501):
    model.train()
    loss = loss_fn(model(X_train), y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        model.eval()
        with torch.no_grad():
            val_mae = (model(X_val) - y_val).abs().mean().item()
        print(f"epoch {epoch:3d}  train MSE {loss.item():.3f}  val MAE {val_mae:.3f}")

# 6. Compare with the baselines on the SAME validation molecules
esol = torch.tensor(df[[ESOL]].values, dtype=torch.float32)[val_idx]
print("ESOL formula val MAE  :", round((esol - y_val).abs().mean().item(), 3))
print("Mean predictor val MAE:", round((y_train.mean() - y_val).abs().mean().item(), 3))
print(dict(zip(FEATURES, model.weight.detach()[0].tolist())))