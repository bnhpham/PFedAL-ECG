"""Server data, client data, the pool/test split and the checks against data leakage."""
import numpy as np
import pandas as pd

from config import DS1, DS2, find_input


def load_database(db, cfg):
    """Model input (beats, 1, 3, 128) and the table with one row per beat."""
    segments = np.load(find_input(f"beats_{db}.npy"))
    table = pd.read_csv(find_input(f"beats_{db}.csv"), dtype={"record": str})
    ratios = table[["pre_rr_ratio", "near_pre_rr_ratio"]].to_numpy(np.float32)
    X = np.stack([segments, *(np.repeat(r[:, None], segments.shape[1], axis=1) for r in ratios.T)], axis=1)[:, None]
    
    keep = (table["y"] < len(cfg.classes)).to_numpy()              # removes F for svdb
    return X[keep], table[keep].reset_index(drop=True)


def split_client(table, cfg, seed):
    """
    Split the beats of ONE client into pool (active learning) and test. Returns row positions.

    Chronological: the first part of the recording is the pool, the rest is the test data.
    Neighbouring segments overlap, so beats at the border that share signal with the pool are dropped.
    """
    n_pool = int(len(table) * cfg.pool_fraction)
    if cfg.split_mode == "random":
        order = np.random.default_rng(seed).permutation(len(table))
        return np.sort(order[:n_pool]), np.sort(order[n_pool:])
    
    pool, test = np.arange(n_pool), np.arange(n_pool, len(table))
    test = test[table["start"].to_numpy()[test] >= table["end"].to_numpy()[pool].max()]
    assert_no_overlap(table, pool, test)
    
    return pool, test


def assert_no_overlap(table, pool, test):
    last_pool_sample, first_test_sample = table["end"].iloc[pool].max(), table["start"].iloc[test].min()
    assert last_pool_sample <= first_test_sample, "pool and test beats share signal: data leakage!"


def load_server_and_clients(cfg):
    """Returns (X, table) of the server and {record: (X_pool, y_pool, X_test, y_test)}, plus the split table."""
    X, table = load_database("mitdb", cfg)
    if cfg.client_db == "mitdb":
        client_records = [r for r in DS2 if not (cfg.exclude_202 and r == "202")]
        is_server = table["record"].isin(DS1).to_numpy()
        X_clients, clients_table = X, table
    else:
        is_server = np.ones(len(table), dtype=bool)
        X_clients, clients_table = load_database(cfg.client_db, cfg)
        client_records = list(clients_table["record"].unique())
    
    server = X[is_server], table[is_server].reset_index(drop=True)

    same_database = cfg.client_db == "mitdb"
    if same_database:
        assert not set(server[1]["record"]) & set(client_records), "a recording is used by server and client"
    if same_database and cfg.exclude_202:
        assert not ("201" in set(server[1]["record"]) and "202" in client_records), "same patient on both sides"
    if cfg.smoke_test:
        client_records = client_records[8:12]                      # includes clients with several classes
        server = server[0][::10], server[1].iloc[::10].reset_index(drop=True)

    clients, split_rows = {}, []
    for i, record in enumerate(client_records):
        rows = np.flatnonzero(clients_table["record"] == record)
        beats = clients_table.iloc[rows]
        pool, test = split_client(beats, cfg, cfg.seed + i)
        y = beats["y"].to_numpy()
        
        clients[record] = X_clients[rows[pool]], y[pool], X_clients[rows[test]], y[test]
        
        for part, idx in [("pool", pool), ("test", test)]:
            split_rows.append(beats.iloc[idx][["record", "r_peak", "label"]].assign(part=part, position=range(len(idx))))
    
    return server, clients, pd.concat(split_rows, ignore_index=True)
