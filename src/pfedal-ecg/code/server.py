"""The server: trains the first model on public data and averages the shared layers of the clients."""
import copy

import pandas as pd
import torch
from flwr.app import ArrayRecord
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg
from sklearn.metrics import f1_score

from config import seed_everything
from model import DEVICE, ECGNet, make_optimizer, predict_proba, split_layers, train_epoch


def train_server_model(X, y, epochs, cfg, X_val=None, y_val=None):
    """Train a new model. With validation data: stop early. Returns the model and the score per epoch."""
    seed_everything(cfg.seed)
    model = ECGNet(len(cfg.classes), cfg.dropout).to(DEVICE)
    optimizer = make_optimizer(model, cfg)
    scores = []
    
    for epoch in range(1, epochs + 1):
        train_epoch(model, X, y, optimizer, cfg)
        if X_val is None:
            continue
        
        predictions = predict_proba(model, X_val).argmax(1)
        scores.append(f1_score(y_val, predictions, average="macro", labels=range(len(cfg.classes)), zero_division=0))
        print(f"pre-training epoch {epoch:>3}: validation macro F1 {scores[-1]:.4f}", flush=True)
        if epoch - (scores.index(max(scores)) + 1) >= cfg.pretrain_patience:
            break
    
    return model, scores


def pretrain(X, table, cfg):
    """1. Find the best number of epochs on a few held-out DS1 patients. 2. Train again on all server patients."""
    X, y = torch.from_numpy(X), torch.tensor(table["y"].to_numpy())
    is_val = torch.tensor(table["record"].isin(cfg.val_records).to_numpy())
    
    _, scores = train_server_model(X[~is_val], y[~is_val], cfg.pretrain_max_epochs, cfg, X[is_val], y[is_val])
    best_epoch = scores.index(max(scores)) + 1
    print(f"best epoch: {best_epoch}, now training on all server patients", flush=True)
    
    model, _ = train_server_model(X, y, best_epoch, cfg)
    
    return model, pd.DataFrame({"epoch": range(1, len(scores) + 1), "val_macro_f1": scores})


class PersonalizedFedAvg(FedAvg):
    """
    Weighted average of the shared layers (paper eq. 6).

    Clients finish in random order. Sorting them first gives exactly the same average in every run.
    """

    def __init__(self, n_clients, history, **kwargs):
        super().__init__(min_available_nodes=n_clients, min_train_nodes=n_clients, min_evaluate_nodes=n_clients, **kwargs)
        self.n_clients, self.history = n_clients, history

    def sort(self, replies):
        replies = list(replies)
        errors = [msg.error.reason for msg in replies if msg.has_error()]
        if errors or len(replies) != self.n_clients:
            raise RuntimeError(f"only {len(replies) - len(errors)} of {self.n_clients} clients finished: {errors[:1]}")
        return sorted(replies, key=lambda msg: msg.content["metrics"]["client-id"])

    def aggregate_train(self, server_round, replies):
        return super().aggregate_train(server_round, self.sort(replies))

    def aggregate_evaluate(self, server_round, replies):
        replies = self.sort(replies)
        for msg in replies:
            self.history.append({"round": server_round, **dict(msg.content["metrics"])})
        return super().aggregate_evaluate(server_round, replies)


def make_server_app(cfg, pretrained, n_clients, history):
    """`history` is a list that collects the test results of every client and round."""
    app = ServerApp()
    base, _ = split_layers(copy.deepcopy(pretrained))

    @app.main()
    def main(grid, context):
        strategy = PersonalizedFedAvg(n_clients, history)
        strategy.start(grid=grid, initial_arrays=ArrayRecord(base), num_rounds=cfg.num_rounds)

    return app
