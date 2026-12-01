"""Build the data the dashboard reads (run after run_experiments.py).

Retrains the selected GNN setting on the reference split (split seed 0, model seed 0)
and saves its prediction for every one of the 1,128 molecules, next to the original
ESOL columns and the split each molecule belongs to.
Writes data/processed/molecules.csv, results/final_curve.csv and results/gnn_best.pt.
Run with:  python make_dashboard_data.py
"""
import json
from pathlib import Path

import pandas as pd
import torch

from pipeline.graphs import load_graphs
from pipeline.train import predict, train_one

DATA = Path("data/raw/delaney-processed.csv")
RESULTS = Path("results")
OUT = Path("data/processed/molecules.csv")
REFERENCE_SPLIT_SEED = "0"
MODEL_SEED = 0
TARGET = "measured log solubility in mols per litre"
ESOL = "ESOL predicted log solubility in mols per litre"

torch.set_num_threads(2)
df, graphs = load_graphs(DATA)
split = json.loads((RESULTS / "splits.json").read_text())[REFERENCE_SPLIT_SEED]
best = json.loads((RESULTS / "best_setting.json").read_text())

# Final GNN on the reference split, best epoch chosen on validation
model, best_epoch, curve, _ = train_one(graphs, split, MODEL_SEED, **best)
torch.save(model.state_dict(), RESULTS / "gnn_best.pt")
pd.DataFrame(curve, columns=["epoch", "train_mae", "val_mae"]).to_csv(RESULTS / "final_curve.csv", index=False)
ids, preds = predict(model, graphs)
print("Final GNN:", best, "best epoch", best_epoch)

# One row per molecule: original ESOL columns + split + GNN prediction
out = df.copy()
out["split"] = "train"
out.loc[split["val"], "split"] = "validation"
out.loc[split["test"], "split"] = "test"
out["logS_gnn"] = pd.Series(preds, index=ids).sort_index().round(4)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)

for name in ["logS_gnn", ESOL]:
    for part in ["validation", "test"]:
        rows = out["split"] == part
        error = (out.loc[rows, name] - out.loc[rows, TARGET]).abs()
        print(f"{name[:12]:12s} {part:10s} MAE {error.mean():.3f}")
print("Wrote", OUT)
