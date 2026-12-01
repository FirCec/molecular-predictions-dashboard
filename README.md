# Understanding Molecular Predictions

Interactive visual analytics dashboard to explore how a Graph Neural Network (GNN)
predicts the aqueous solubility of molecules (ESOL dataset), where it succeeds or
fails, and how faithful its explanations are.

Master Project "Visualization and Artificial Intelligence", RPTU, Winter 2026/27.

## Setup

```bash
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt          # dashboard only
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt    # + training (GNN)
python check_install.py                            # smoke test
```

## Pipeline (Task 1)

```bash
python run_experiments.py      # settings exploration -> results/runs.csv, curves.csv, splits.json, best_setting.json
python make_dashboard_data.py  # final GNN + linear baseline + RDKit characteristics -> data/processed/molecules.csv
streamlit run app.py           # dashboard
```

| Folder / file | Content |
|---|---|
| `pipeline/graphs.py` | SMILES -> graph (29 one-hot atom features, bonds in both directions), train/val/test split |
| `pipeline/model.py` | GNN: GCN or GIN layers, mean or sum pooling, linear head |
| `pipeline/train.py` | training loop, best epoch chosen on validation MAE |
| `results/` | all runs, learning curves, splits, selected setting, final model weights |
| `data/processed/molecules.csv` | one row per molecule: measured log S, GNN / ESOL / linear predictions, split, characteristics |

## Data

`data/raw/delaney-processed.csv`: ESOL dataset (Delaney, 2004), 1,128 molecules
with measured log solubility (mol/L).
