"""Runs the complete pipeline: python train.py --config config.json"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")         # do not send usage statistics to Flower or Ray
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
os.environ.setdefault("MPLBACKEND", "Agg")                   # save plots without opening a window

import numpy as np
import pandas as pd
import ray
import torch
from flwr.simulation import run_simulation

from client import make_client_app
from config import Config, output_dir, save_json
from dataset import load_server_and_clients
from evaluation import compare_with_paper, evaluate, plot_clients, plot_confusion_matrix, plot_rounds
from model import DEVICE, predict_proba, split_layers
from server import make_server_app, pretrain


def import_torch_first():
    """Runs at the start of every client process, before Flower is loaded there.

    Flower also loads TensorFlow if it is installed (as on Kaggle). If that happens before torch is loaded,
    the GPU version of dropout can crash with "SIGFPE" (division by zero).
    """
    import torch  # noqa: F401


def start_ray(cfg):
    """Start Ray, which runs the clients as separate processes. Flower then uses it instead of starting its own."""
    paths = [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]
    env_vars = {"PYTHONPATH": os.pathsep.join(p for p in paths if p)}
    if cfg.client_gpus == 0:
        env_vars["CUDA_VISIBLE_DEVICES"] = "-1"              # hide the GPU, so the clients use the CPU
    ray.init(include_dashboard=False, runtime_env={"env_vars": env_vars, "worker_process_setup_hook": import_torch_first})


def main(cfg):
    out = output_dir("02_training_and_eval")
    for folder in ["client_data", "clients"]:
        (out / folder).mkdir(exist_ok=True)
    cfg.save(out / "config_used.json")
    print("device:", DEVICE)

    # 1. data: every client gets its own file and never sees the data of others
    (X_server, server_table), clients, split = load_server_and_clients(cfg)
    split.to_csv(out / "split_indices.csv", index=False)
    records = list(clients)
    for record, (X_pool, y_pool, X_test, y_test) in clients.items():
        np.savez(out / "client_data" / f"{record}.npz", X_pool=X_pool, y_pool=y_pool, X_test=X_test, y_test=y_test)
    
    print(f"server: {len(X_server)} beats, {len(records)} clients, "
          f"{(split['part'] == 'pool').sum()} pool beats, {(split['part'] == 'test').sum()} test beats")

    # 2. the server trains the first model on public data
    pretrained, pretrain_history = pretrain(X_server, server_table, cfg)
    pretrain_history.to_csv(out / "pretrain_history.csv", index=False)
    torch.save(pretrained.state_dict(), out / "pretrained.pt")
    
    n_total = sum(p.numel() for p in pretrained.parameters())
    n_shared = sum(v.numel() for v in split_layers(pretrained)[0].values())
    print(f"parameters: {n_total}, sent per round: {n_shared} ({100 * n_shared / n_total:.2f}%)")
    assert n_shared == 31_040 and (len(cfg.classes) != 4 or n_total == 1_605_636), "model differs from the paper"

    # round 0: the pre-trained model without any personalization, as a reference
    y_test = np.concatenate([clients[r][3] for r in records])
    probs_before = [predict_proba(pretrained, torch.from_numpy(clients[r][2])) for r in records]
    history = [{"round": 0, "client-id": i, "num-examples": len(p), "accuracy": float((p.argmax(1) == clients[r][3]).mean())}
               for i, (r, p) in enumerate(zip(records, probs_before))]

    # 3. federated rounds
    resources = {"num_cpus": cfg.client_cpus, "num_gpus": cfg.client_gpus if DEVICE == "cuda" else 0.0}
    start_ray(cfg)
    run_simulation(server_app=make_server_app(cfg, pretrained, len(records), history),
                   client_app=make_client_app(cfg, records, str(out)),
                   num_supernodes=len(records), backend_config={"client_resources": resources})
    
    history = pd.DataFrame(history)
    assert history["round"].max() == cfg.num_rounds, "the simulation stopped early, see the messages above"
    history["record"] = history["client-id"].map(lambda i: records[i])
    history.to_csv(out / "history.csv", index=False)

    # 4. final evaluation of the personalized models
    results = {r: np.load(out / "clients" / f"{r}.npz") for r in records}
    probs_after = [results[r]["probs"] for r in records]
    save_queried(split, results, cfg).to_csv(out / "queried_indices.csv", index=False)
    
    predictions = split[split["part"] == "test"].drop(columns="part").reset_index(drop=True)
    predictions[[f"prob_{c}" for c in cfg.classes]] = np.concatenate(probs_after)
    predictions.to_csv(out / "test_predictions.csv", index=False)

    summary = {}
    for name, probs in [("pretrained", probs_before), ("personalized", probs_after)]:
        per_class, overall, cm = evaluate(y_test, np.concatenate(probs), cfg.classes)
        per_class.to_csv(out / f"per_class_{name}.csv")
        summary[name] = overall
        print(f"\n===== {name} model, test data =====\n{per_class.round(2).to_string()}\n"
              + ", ".join(f"{k} {v:.2f}" for k, v in overall.items()))
    print("\n===== comparison with the paper (%) =====")
    compare_with_paper(per_class, overall, cfg.client_db)
    
    if "202" in records:
        keep = (predictions["record"] != "202").to_numpy()
        summary["personalized_without_202"] = evaluate(y_test[keep], np.concatenate(probs_after)[keep], cfg.classes)[1]
        print("without patient 202:", summary["personalized_without_202"])
    
    save_json(summary, out / "summary.json")

    plot_confusion_matrix(cm, cfg.classes, out / "confusion_matrix.png")
    plot_rounds(history, out / "rounds.png")
    accuracy = [[100 * (p.argmax(1) == clients[r][3]).mean() for r, p in zip(records, probs)] for probs in (probs_before, probs_after)]
    plot_clients(records, *accuracy, out / "clients.png")


def save_queried(split, results, cfg):
    """Table of all beats that were labelled by active learning, with a check that they come from the pool."""
    pool = split[split["part"] == "pool"].drop(columns="part").set_index(["record", "position"])
    keys = [(r, int(i)) for r, res in results.items() for i in res["labelled"]]
    
    assert len(set(keys)) == len(keys) and all(k in pool.index for k in keys), "queried beat outside the pool"
    assert all(len(res["labelled"]) <= cfg.label_budget for res in results.values()), "label budget exceeded"
    return pool.loc[keys].reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="JSON file with settings (default: the values in config.py)")
    args = parser.parse_args()
    main(Config.load(args.config) if args.config else Config())
