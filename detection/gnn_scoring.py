"""GNN-driven time-series anomaly scores (paper Sec. III-D).

For every window snapshot G_t the trained GNN produces a raw node score.  Each
node is standardised against its own distribution on NORMAL training snapshots
(z_n), the window score is the mean of the top-k node z-scores, and window
scores are mapped back to 1 Hz timesteps (max over windows covering a step).
No hand-crafted statistical detector is mixed in.
"""
import numpy as np
from detection.training import score_snapshots


def topk_mean(z: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(k, z.shape[1]))
    return np.sort(z, axis=1)[:, -k:].mean(axis=1)


def windows_to_timesteps(win_scores, ends, window, T):
    starts = ends - window + 1
    ts = np.full(T, -np.inf, dtype=np.float64)
    for j in range(window):
        idx = starts + j
        ok = idx < T
        ts[idx[ok]] = np.maximum(ts[idx[ok]], win_scores[ok])
    finite = np.isfinite(ts)
    ts[~finite] = ts[finite].min() if finite.any() else 0.0
    return ts.astype(np.float32)


def gnn_detection_scores(model, graph_data, X_tr, tr_ends, X_te, te_ends,
                         T_train, T_test, device="cpu", topk=3):
    ei = graph_data.edge_index
    raw_tr = score_snapshots(model, X_tr, ei, device)
    raw_te = score_snapshots(model, X_te, ei, device)
    mu = raw_tr.mean(0); sd = raw_tr.std(0) + 1e-8
    z_tr = (raw_tr - mu) / sd; z_te = (raw_te - mu) / sd
    win_tr = topk_mean(z_tr, topk); win_te = topk_mean(z_te, topk)
    w = graph_data.window
    return {
        "ts_train": windows_to_timesteps(win_tr, tr_ends, w, T_train),
        "ts_test": windows_to_timesteps(win_te, te_ends, w, T_test),
        "z_test": z_te.astype(np.float32), "win_test": win_te, "raw_test": raw_te,
        "node_mu": mu, "node_sd": sd,
        "raw_train_mean": raw_tr.mean(), "n_train_windows": int(raw_tr.shape[0]),
        "n_test_windows": int(raw_te.shape[0]),
    }
