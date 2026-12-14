"""Neural models for conversion prediction: Wide & Deep and DeepFM (PyTorch).

Both models take the same input:
  x_cat : LongTensor (batch, n_fields)  - one integer index per categorical field,
          already offset so that every field has its own index range
  x_num : FloatTensor (batch, n_numeric) - standardised numeric features
"""
import copy

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score


class FeaturesLinear(nn.Module):
    """First-order part: one weight per category, plus a linear term for numeric features."""

    def __init__(self, n_categories, n_numeric):
        super().__init__()
        self.cat_weight = nn.Embedding(n_categories, 1)
        self.num_linear = nn.Linear(n_numeric, 1)
        nn.init.zeros_(self.cat_weight.weight)

    def forward(self, x_cat, x_num):
        return self.cat_weight(x_cat).sum(dim=1) + self.num_linear(x_num)


def mlp(input_dim, hidden_dims, dropout):
    layers = []
    for h in hidden_dims:
        layers += [nn.Linear(input_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        input_dim = h
    layers.append(nn.Linear(input_dim, 1))
    return nn.Sequential(*layers)


class WideAndDeep(nn.Module):
    """Wide & Deep (Cheng et al., 2016): a linear 'wide' part plus an MLP on embeddings."""

    def __init__(self, n_categories, n_fields, n_numeric, embed_dim=8,
                 hidden_dims=(64, 32), dropout=0.2):
        super().__init__()
        self.wide = FeaturesLinear(n_categories, n_numeric)
        self.embedding = nn.Embedding(n_categories, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.01)
        self.deep = mlp(n_fields * embed_dim + n_numeric, hidden_dims, dropout)

    def forward(self, x_cat, x_num):
        emb = self.embedding(x_cat)                       # (batch, fields, dim)
        deep_in = torch.cat([emb.flatten(1), x_num], dim=1)
        return (self.wide(x_cat, x_num) + self.deep(deep_in)).squeeze(1)


class DeepFM(nn.Module):
    """DeepFM (Guo et al., 2017): linear part + factorization machine + MLP.

    The FM and the MLP share the same embeddings. The FM models all pairwise
    interactions between fields with the identity
    sum_{i<j} <v_i, v_j> = 0.5 * ((sum_i v_i)^2 - sum_i v_i^2).
    """

    def __init__(self, n_categories, n_fields, n_numeric, embed_dim=8,
                 hidden_dims=(64, 32), dropout=0.2):
        super().__init__()
        self.linear = FeaturesLinear(n_categories, n_numeric)
        self.embedding = nn.Embedding(n_categories, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.01)
        self.deep = mlp(n_fields * embed_dim + n_numeric, hidden_dims, dropout)

    def forward(self, x_cat, x_num):
        emb = self.embedding(x_cat)
        square_of_sum = emb.sum(dim=1).pow(2)
        sum_of_square = emb.pow(2).sum(dim=1)
        fm = 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)
        deep_in = torch.cat([emb.flatten(1), x_num], dim=1)
        return (self.linear(x_cat, x_num) + fm + self.deep(deep_in)).squeeze(1)


def predict(model, x_cat, x_num, batch_size=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x_cat), batch_size):
            logits = model(x_cat[i:i + batch_size], x_num[i:i + batch_size])
            out.append(torch.sigmoid(logits))
    return torch.cat(out).numpy()


def train(model, train_data, valid_data, epochs=20, batch_size=1024, lr=1e-3,
          weight_decay=1e-5, patience=3, seed=42, verbose=True):
    """Train with Adam and early stopping on validation AUC. Returns the best model and history."""
    torch.manual_seed(seed)
    x_cat, x_num, y = train_data
    v_cat, v_num, v_y = valid_data
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)

    best_auc, best_state, bad_epochs, history = -np.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        total = 0.0
        for i in range(0, len(y), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(x_cat[idx], x_num[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        valid_auc = roc_auc_score(v_y.numpy(), predict(model, v_cat, v_num))
        history.append({"epoch": epoch, "train_loss": total / len(y), "valid_auc": valid_auc})
        if verbose:
            print(f"epoch {epoch:2d}  train loss {total / len(y):.4f}  valid AUC {valid_auc:.4f}")
        if valid_auc > best_auc:
            best_auc, best_state, bad_epochs = valid_auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model, history
