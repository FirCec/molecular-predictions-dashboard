"""Settings exploration for Task 1. Writes results/runs.csv and results/curves.csv.

Stage A: architecture (GCN, GIN) x pooling (mean, sum), on 3 split seeds.
Stage B: one setting changed at a time around the best stage-A setting, on 3 split seeds.
Stage C: best setting with 2 more model seeds on the 3 split seeds (model vs split effect).
Selection rule: lowest mean validation MAE over the split seeds. Test is only read at the end.
Run with:  python run_experiments.py
"""
import json
from pathlib import Path

import pandas as pd
import torch

from pipeline.graphs import load_graphs, split_indices
from pipeline.train import metrics, train_one

DATA = Path("data/raw/delaney-processed.csv")
OUT = Path("results")
SPLIT_SEEDS = [0, 1, 2]
BASE = dict(conv="gcn", pooling="mean", hidden=64, layers=3, dropout=0.1, lr=1e-3)
VARIATIONS = {"hidden": [32, 128], "layers": [2, 4], "dropout": [0.0, 0.3], "lr": [3e-4, 3e-3]}

torch.set_num_threads(2)
OUT.mkdir(exist_ok=True)
df, graphs = load_graphs(DATA)
splits = {}
for s in SPLIT_SEEDS:
    tr, va, te = split_indices(len(graphs), s)
    splits[s] = {"train": tr, "val": va, "test": te}
(OUT / "splits.json").write_text(json.dumps(splits))

runs, curves = [], []


def run(stage, settings, split_seed, model_seed=0):
    run_id = len(runs)
    split = splits[split_seed]
    model, best_epoch, curve, secs = train_one(graphs, split, model_seed, **settings)
    row = dict(run_id=run_id, stage=stage, split_seed=split_seed, model_seed=model_seed, **settings,
               best_epoch=best_epoch, seconds=round(secs, 1))
    for part in ["train", "val", "test"]:
        mae, rmse = metrics(model, [graphs[i] for i in split[part]])
        row[f"{part}_mae"], row[f"{part}_rmse"] = round(mae, 4), round(rmse, 4)
    runs.append(row)
    curves.extend(dict(run_id=run_id, epoch=e, train_mae=a, val_mae=b) for e, a, b in curve)
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False)
    print(f"run {run_id:2d} {stage} split {split_seed} model {model_seed} {settings} "
          f"-> val {row['val_mae']:.3f} (epoch {best_epoch}, {secs:.0f}s)", flush=True)


def best_setting(stage_rows):
    """Settings with the lowest mean validation MAE over split seeds."""
    keys = list(BASE)
    table = pd.DataFrame(stage_rows).groupby(keys, as_index=False)["val_mae"].mean()
    best = table.sort_values("val_mae").iloc[0]
    return {k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in keys}


# Stage A
for conv in ["gcn", "gin"]:
    for pooling in ["mean", "sum"]:
        for s in SPLIT_SEEDS:
            run("A", {**BASE, "conv": conv, "pooling": pooling}, s)
best = best_setting([r for r in runs if r["stage"] == "A"])
print("Best after stage A:", best, flush=True)

# Stage B
for key, values in VARIATIONS.items():
    for value in values:
        for s in SPLIT_SEEDS:
            run("B", {**best, key: value}, s)
best = best_setting(runs)
print("Best after stage B:", best, flush=True)

# Stage C
for model_seed in [1, 2]:
    for s in SPLIT_SEEDS:
        run("C", best, s, model_seed)
(OUT / "best_setting.json").write_text(json.dumps(best, indent=2))
print("Done. Best setting:", best)
