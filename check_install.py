"""Check that PyTorch, PyTorch Geometric and RDKit are installed and work together."""
import sys

import torch
import torch_geometric
from rdkit import Chem, rdBase
from torch_geometric.nn import GCNConv
from torch_geometric.utils import from_smiles

print(f"Python            : {sys.version.split()[0]}")
print(f"PyTorch           : {torch.__version__}")
print(f"PyTorch Geometric : {torch_geometric.__version__}")
print(f"RDKit             : {rdBase.rdkitVersion}")
print(f"GPU available     : {torch.cuda.is_available()}")

# 1. PyTorch: a tensor and a simple operation
x = torch.tensor([1.0, 2.0, 3.0])
print(f"\n[PyTorch] tensor x * 2 = {x * 2}")

# 2. RDKit: read a SMILES string (ethanol)
mol = Chem.MolFromSmiles("CCO")
print(f"[RDKit] ethanol: {mol.GetNumAtoms()} heavy atoms, {mol.GetNumBonds()} bonds")

# 3. PyTorch Geometric: turn the SMILES into a graph
graph = from_smiles("CCO")
print(f"[PyG] graph: {graph}")

# 4. One GNN layer on that graph
conv = GCNConv(in_channels=graph.num_node_features, out_channels=4)
out = conv(graph.x.float(), graph.edge_index)
print(f"[PyG] GCNConv output shape: {tuple(out.shape)}  (3 atoms x 4 features)")

print("\nAll good: the three libraries work together.")
