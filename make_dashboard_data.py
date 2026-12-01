"""Build the data the dashboard reads (run after run_experiments.py).

1. Retrains the selected GNN setting on the reference split (split seed 0, model seed 0)
   and saves its predictions for all 1,128 molecules.
2. Trains the linear descriptor baseline on the same training molecules.
3. Computes molecular characteristics with RDKit.
Writes data/processed/molecules.csv, results/final_curve.csv and results/gnn_best.pt.
Run with:  python make_dashboard_data.py
"""
import json
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Crippen
from torch import nn

from pipeline.graphs import load_graphs
from pipeline.train import predict, train_one

DATA = Path("data/raw/delaney-processed.csv")
RESULTS = Path("results")
OUT = Path("data/processed/molecules.csv")
REFERENCE_SPLIT_SEED = "0"
MODEL_SEED = 0
TARGET = "measured log solubility in mols per litre"
DESCRIPTORS = ["Molecular Weight", "Number of H-Bond Donors", "Number of Rings",
               "Number of Rotatable Bonds", "Polar Surface Area"]
HALOGENS = {"F", "Cl", "Br", "I"}

torch.set_num_threads(2)
df, graphs = load_graphs(DATA)
split = json.loads((RESULTS / "splits.json").read_text())[REFERENCE_SPLIT_SEED]
best = json.loads((RESULTS / "best_setting.json").read_text())

# 1. Final GNN on the reference split
model, best_epoch, curve, _ = train_one(graphs, split, MODEL_SEED, **best)
torch.save(model.state_dict(), RESULTS / "gnn_best.pt")
pd.DataFrame(curve, columns=["epoch", "train_mae", "val_mae"]).to_csv(RESULTS / "final_curve.csv", index=False)
ids, preds = predict(model, graphs)
gnn = pd.Series(preds, index=ids).sort_index()
print("Final GNN:", best, "best epoch", best_epoch)

# 2. Linear descriptor baseline (step 2), same training molecules, standardised on train only
X = torch.tensor(df[DESCRIPTORS].values, dtype=torch.float32)
y = torch.tensor(df[[TARGET]].values, dtype=torch.float32)
tr = split["train"]
mean, std = X[tr].mean(dim=0), X[tr].std(dim=0)
Xs = (X - mean) / std
torch.manual_seed(MODEL_SEED)
linear = nn.Linear(len(DESCRIPTORS), 1)
optimizer = torch.optim.Adam(linear.parameters(), lr=0.05)
for _ in range(500):
    loss = nn.MSELoss()(linear(Xs[tr]), y[tr])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
with torch.no_grad():
    linear_pred = linear(Xs)[:, 0].numpy()

# 3. Assemble one row per molecule
part = pd.Series("train", index=df.index)
part[split["val"]] = "validation"
part[split["test"]] = "test"
rows = []
for smiles in df["smiles"]:
    mol = Chem.MolFromSmiles(smiles)
    atoms = list(mol.GetAtoms())
    n_aromatic = sum(a.GetIsAromatic() for a in atoms)
    rows.append(dict(
        heavy_atoms=len(atoms),
        aromatic_atoms=n_aromatic,
        aromatic_proportion=round(n_aromatic / len(atoms), 3),
        halogens=sum(a.GetSymbol() in HALOGENS for a in atoms),
        n_and_o_atoms=sum(a.GetSymbol() in {"N", "O"} for a in atoms),
        logp=round(Crippen.MolLogP(mol), 3),
    ))
out = pd.concat([df, pd.DataFrame(rows)], axis=1)
out["split"] = part
out["logS_gnn"] = gnn.values.round(4)
out["logS_linear"] = linear_pred.round(4)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)

for name in ["logS_gnn", "ESOL predicted log solubility in mols per litre", "logS_linear"]:
    for p in ["validation", "test"]:
        err = (out.loc[out.split == p, name] - out.loc[out.split == p, TARGET]).abs()
        print(f"{name[:12]:12s} {p:10s} MAE {err.mean():.3f}")
print("Wrote", OUT)
