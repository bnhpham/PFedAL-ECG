"""One client = one patient with a wearable. Runs inside the Flower simulation."""
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from active_learning import query
from config import seed_everything
from losses import class_scaling
from model import DEVICE, ECGNet, make_optimizer, predict_proba, split_layers, train_epoch


def load_model(base, personal, cfg):
    model = ECGNet(len(cfg.classes), cfg.dropout).to(DEVICE)
    model.load_state_dict({**base, **personal})
    return model


def local_training(model, X_pool, y_pool, labelled, server_round, cfg):
    """Active learning followed by training on the labelled beats. Returns all labelled positions."""
    
    labelled = query(predict_proba(model, X_pool), labelled, cfg.queries_per_round, cfg.label_budget)
    X, y = X_pool[labelled], y_pool[labelled]                # the only place where pool labels are read
    scale = class_scaling(y, len(cfg.classes), cfg.alpha)
    optimizer = make_optimizer(model, cfg, epochs_done=(server_round - 1) * cfg.local_epochs)
    
    for _ in range(cfg.local_epochs):
        train_epoch(model, X, y, optimizer, cfg, scale)
    
    return labelled


def make_client_app(cfg, records, run_dir):
    """`records`: list of client recordings, `run_dir`: folder with the client data and the pre-trained model."""
    app = ClientApp()
    run_dir = Path(run_dir)

    def load(msg, context):
        # Flower creates the client again in every round, so its memory lives in context.state
        client_id = int(context.node_config["partition-id"])
        data = np.load(run_dir / "client_data" / f"{records[client_id]}.npz")
        
        if "personal" in context.state:
            personal = context.state["personal"].to_torch_state_dict()
        else:                                                # first round: start with the pre-trained model
            personal = split_layers(load_pretrained(cfg, run_dir))[1]
        
        model = load_model(msg.content["arrays"].to_torch_state_dict(), personal, cfg)
        
        return client_id, data, model, msg.content["config"]["server-round"]

    @app.train()
    def train(msg, context):
        client_id, data, model, server_round = load(msg, context)
        seed_everything(cfg.seed + 1000 * server_round + client_id)
        
        labelled = list(context.state["memory"]["labelled"]) if "memory" in context.state else []
        X_pool, y_pool = torch.from_numpy(data["X_pool"]), torch.from_numpy(data["y_pool"])
        labelled = local_training(model, X_pool, y_pool, labelled, server_round, cfg)
        
        base, personal = split_layers(model)
        context.state["personal"] = ArrayRecord(personal)    # stays on the client
        context.state["memory"] = ConfigRecord({"labelled": labelled})
        
        metrics = MetricRecord({"num-examples": len(X_pool), "client-id": client_id})
        
        return Message(RecordDict({"arrays": ArrayRecord(base), "metrics": metrics}), reply_to=msg)

    @app.evaluate()
    def evaluate(msg, context):
        client_id, data, model, server_round = load(msg, context)
        probs = predict_proba(model, torch.from_numpy(data["X_test"]))
        correct = int((probs.argmax(1) == data["y_test"]).sum())
        
        if server_round == cfg.num_rounds:                   # save the final personalized model and its predictions
            out = run_dir / "clients"
            torch.save(model.state_dict(), out / f"{records[client_id]}.pt")
            np.savez(out / f"{records[client_id]}.npz", probs=probs, labelled=context.state["memory"]["labelled"])
        
        metrics = MetricRecord({"num-examples": len(probs), "client-id": client_id, "accuracy": correct / len(probs)})
        
        return Message(RecordDict({"metrics": metrics}), reply_to=msg)

    return app


def load_pretrained(cfg, run_dir):
    model = ECGNet(len(cfg.classes), cfg.dropout)
    model.load_state_dict(torch.load(Path(run_dir) / "pretrained.pt", map_location="cpu"))
    return model
