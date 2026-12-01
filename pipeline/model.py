"""The graph neural network: message passing over bonds, then one number per molecule."""
from torch import nn
from torch_geometric.nn import GCNConv, GINConv, global_add_pool, global_mean_pool


class GNN(nn.Module):
    """Graph layers (GCN or GIN) -> pooling (mean or sum) -> linear head (log S)."""

    def __init__(self, in_features, hidden=64, layers=3, dropout=0.1, conv="gcn", pooling="mean"):
        super().__init__()
        self.convs = nn.ModuleList()
        for k in range(layers):
            size_in = in_features if k == 0 else hidden
            if conv == "gcn":
                self.convs.append(GCNConv(size_in, hidden))
            elif conv == "gin":
                mlp = nn.Sequential(nn.Linear(size_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
                self.convs.append(GINConv(mlp))
            else:
                raise ValueError(f"Unknown conv: {conv}")
        self.pool = global_mean_pool if pooling == "mean" else global_add_pool
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()   # each atom mixes its features with its neighbours'
            x = self.dropout(x)
        molecule_vector = self.pool(x, batch)  # one vector per molecule
        return self.head(molecule_vector)      # one predicted log S per molecule
