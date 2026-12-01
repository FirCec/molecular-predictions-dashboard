"""Train one GNN with given settings; keep the epoch with the best validation MAE."""
import copy
import time

import torch
from torch import nn
from torch_geometric.loader import DataLoader

from pipeline.model import GNN


def predict(model, graphs, batch_size=256):
    """Return (mol_ids, predictions) for a list of graphs."""
    model.eval()
    ids, preds = [], []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=batch_size):
            preds.append(model(batch.x, batch.edge_index, batch.batch)[:, 0])
            ids.append(batch.mol_id)
    return torch.cat(ids).tolist(), torch.cat(preds).tolist()


def metrics(model, graphs):
    """MAE and RMSE (log S units) of the model on a list of graphs."""
    _, preds = predict(model, graphs)
    p = torch.tensor(preds)
    t = torch.tensor([g.y.item() for g in graphs])
    return (p - t).abs().mean().item(), ((p - t) ** 2).mean().sqrt().item()


def train_one(graphs, split, model_seed, hidden=64, layers=3, dropout=0.1, lr=1e-3,
              epochs=300, batch_size=32, conv="gcn", pooling="sum"):
    """Train on split["train"], select the best epoch on split["val"].

    Returns the model at its best epoch, the best epoch, the learning curve
    (epoch, train MAE, val MAE) and the training time in seconds.
    """
    torch.manual_seed(model_seed)  # model seed: initial weights, dropout, batch order
    train = [graphs[i] for i in split["train"]]
    val = [graphs[i] for i in split["val"]]
    loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    model = GNN(graphs[0].num_node_features, hidden, layers, dropout, conv, pooling)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val, best_epoch, best_state, curve = float("inf"), 0, None, []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            loss = loss_fn(model(batch.x, batch.edge_index, batch.batch), batch.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_mae, val_mae = metrics(model, train)[0], metrics(model, val)[0]
        curve.append((epoch, train_mae, val_mae))
        if val_mae < best_val:
            best_val, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_epoch, curve, time.time() - start
