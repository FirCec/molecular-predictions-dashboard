"""Turn SMILES strings into PyTorch Geometric graphs and split them."""
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
DEGREES = [0, 1, 2, 3, 4]
NUM_HS = [0, 1, 2, 3, 4]
HYBRIDIZATIONS = ["SP", "SP2", "SP3"]
CHARGES = [-1, 0, 1]


def one_hot(value, choices, other=False):
    """Return a list of 0/1 with a 1 at the position of value in choices."""
    vector = [1 if value == choice else 0 for choice in choices]
    if other:
        vector.append(0 if value in choices else 1)
    return vector


def atom_features(atom):
    """Describe one atom with 29 numbers (one-hot codes and yes/no flags)."""
    return (
        one_hot(atom.GetSymbol(), ELEMENTS, other=True)
        + one_hot(atom.GetDegree(), DEGREES)
        + one_hot(atom.GetTotalNumHs(), NUM_HS)
        + one_hot(str(atom.GetHybridization()), HYBRIDIZATIONS, other=True)
        + [int(atom.GetIsAromatic()), int(atom.IsInRing())]
        + one_hot(atom.GetFormalCharge(), CHARGES)
    )


def smiles_to_graph(smiles, target):
    """Build one graph: x (atoms x 29), edge_index (2 x arrows), y (1 x 1)."""
    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    starts, ends = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        starts += [i, j]
        ends += [j, i]
    edge_index = torch.tensor([starts, ends], dtype=torch.long)
    y = torch.tensor([[target]], dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, y=y)


def load_graphs(csv_path):
    """Read the ESOL CSV and return (dataframe, list of graphs)."""
    df = pd.read_csv(csv_path)
    graphs = []
    for i, row in df.iterrows():
        graph = smiles_to_graph(row["smiles"], row["measured log solubility in mols per litre"])
        graph.mol_id = i
        graphs.append(graph)
    return df, graphs


def split_indices(n, split_seed, train_frac=0.8, val_frac=0.1):
    """Shuffle 0..n-1 with a fixed seed and cut into train / val / test."""
    generator = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=generator).tolist()
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
