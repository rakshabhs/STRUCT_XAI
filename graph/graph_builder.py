"""Graph construction (paper Sec. III-C).

G_t = (V, E, X_t),  |V| = 51.
  * V  : one node per sensor/actuator.
  * E  : physical plant-topology edges (chain inside a stage + inter-stage links)
         UNION strongly-correlated pairs {(i,j) : |Pearson r_ij| > tau}
         where r is computed on NORMAL training data only.
  * X_t: node features of the sliding window ending at time t
         [mean, std, min, max, last, slope*window] (6) + 3 static topology
         features [degree, weighted degree, stage index] = 9 dims.
"""
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from config import (N_SENSORS, SWAT_PROCESS_OF, DEFAULT_WINDOW, DEFAULT_STRIDE,
                    DEFAULT_CORR_THRESHOLD)

N_DYNAMIC_FEATS = 6
N_STATIC_FEATS = 3


def build_edges(swat_data: dict, corr_threshold: float = DEFAULT_CORR_THRESHOLD):
    """Return (edge_index [2,E], edge_weight [E], edge_is_corr [E] bool, info)."""
    X = swat_data["X_train"]
    phys = swat_data["edge_index"]                       # bidirectional, unique
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(X.T).astype(np.float32)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    pairs = set(zip(phys[0].tolist(), phys[1].tolist()))
    n_phys = len(pairs)
    n_corr_added = 0
    if corr_threshold is not None and corr_threshold <= 1.0:
        ii, jj = np.where(np.abs(corr) > corr_threshold)
        for a, b in zip(ii.tolist(), jj.tolist()):
            if a != b and (a, b) not in pairs:
                pairs.add((a, b)); n_corr_added += 1
    pairs = sorted(pairs)
    src = [a for a, _ in pairs]; dst = [b for _, b in pairs]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    phys_set = set(zip(phys[0].tolist(), phys[1].tolist()))
    is_corr = np.array([(a, b) not in phys_set for a, b in pairs], dtype=bool)
    ew = np.array([abs(corr[a, b]) for a, b in pairs], dtype=np.float32)
    info = {"n_physical_directed_edges": n_phys,
            "n_correlation_directed_edges_added": n_corr_added,
            "corr_threshold": corr_threshold,
            "n_total_directed_edges": len(pairs)}
    return edge_index, torch.from_numpy(ew), torch.from_numpy(is_corr), info


def static_node_features(edge_index, edge_weight):
    N = N_SENSORS
    deg = torch.zeros(N); deg.scatter_add_(0, edge_index[0], torch.ones(edge_index.shape[1]))
    wdeg = torch.zeros(N); wdeg.scatter_add_(0, edge_index[0], edge_weight)
    stage = torch.tensor([int(SWAT_PROCESS_OF[i][1]) for i in range(N)], dtype=torch.float32)
    return torch.stack([deg / deg.max().clamp(min=1e-8),
                        wdeg / wdeg.max().clamp(min=1e-8),
                        (stage - 1) / 5.0], dim=1)          # [N,3]


def window_stats(X: np.ndarray, window: int, stride: int, chunk: int = 20000):
    """Sliding-window statistics. X:[T,N] -> feats [W,N,6], ends [W] (index of last sample)."""
    T, N = X.shape
    if T < window:
        raise ValueError(f"Series length {T} shorter than window {window}")
    view = sliding_window_view(X, window, axis=0)[::stride]        # [W,N,window] (a view)
    W = view.shape[0]
    t = np.arange(window, dtype=np.float32); tc = t - t.mean(); denom = float((tc ** 2).sum())
    out = np.empty((W, N, N_DYNAMIC_FEATS), dtype=np.float32)
    for s in range(0, W, chunk):
        v = np.asarray(view[s:s + chunk], dtype=np.float32)
        out[s:s + chunk, :, 0] = v.mean(-1)
        out[s:s + chunk, :, 1] = v.std(-1)
        out[s:s + chunk, :, 2] = v.min(-1)
        out[s:s + chunk, :, 3] = v.max(-1)
        out[s:s + chunk, :, 4] = v[..., -1]
        out[s:s + chunk, :, 5] = ((v - v.mean(-1, keepdims=True)) * tc).sum(-1) / denom * window
    ends = np.arange(W) * stride + window - 1
    return out, ends


def build_temporal_graph_swat(swat_data: dict, window: int = DEFAULT_WINDOW,
                              stride: int = DEFAULT_STRIDE,
                              corr_threshold: float = DEFAULT_CORR_THRESHOLD,
                              max_train_windows: int = 20000) -> Data:
    """Build the sensor graph and the feature-normalisation statistics.

    The returned Data holds the topology and a *reference* snapshot (mean of
    training snapshots) in `.x`; per-timestep snapshots are produced by
    `make_snapshots`.
    """
    edge_index, edge_weight, is_corr, info = build_edges(swat_data, corr_threshold)
    static = static_node_features(edge_index, edge_weight)

    feats, ends = window_stats(swat_data["X_train"], window, stride)
    if feats.shape[0] > max_train_windows:                       # even sub-sampling
        sel = np.linspace(0, feats.shape[0] - 1, max_train_windows).astype(int)
        feats = feats[sel]
    mu = feats.mean(0)                                           # [N,6]
    sd = feats.std(0) + 1e-4
    ref_dyn = torch.from_numpy(np.zeros_like(mu))                # normalised mean snapshot = 0
    x_ref = torch.cat([ref_dyn, static], dim=1)                  # [N,9]

    data = Data(x=x_ref, edge_index=edge_index, edge_weight=edge_weight)
    data.edge_is_corr = is_corr
    data.static_feats = static
    data.feat_mu = torch.from_numpy(mu); data.feat_sd = torch.from_numpy(sd)
    data.window = window; data.stride = stride
    data.graph_info = info
    print(f"[Graph] Nodes={N_SENSORS}  directed edges={info['n_total_directed_edges']} "
          f"(physical={info['n_physical_directed_edges']}, +corr(|r|>{corr_threshold})="
          f"{info['n_correlation_directed_edges_added']})  window={window} stride={stride} "
          f"feature dim={x_ref.shape[1]}")
    return data


def make_snapshots(swat_data: dict, graph_data: Data, split: str = "test",
                   max_windows: int | None = None):
    """Per-window graph snapshots X_t. Returns (X_snap [W,N,9] float32 tensor, ends [W] ndarray)."""
    X = swat_data["X_train"] if split == "train" else swat_data["X_test"]
    feats, ends = window_stats(X, graph_data.window, graph_data.stride)
    if max_windows is not None and feats.shape[0] > max_windows:
        sel = np.linspace(0, feats.shape[0] - 1, max_windows).astype(int)
        feats, ends = feats[sel], ends[sel]
    feats = (feats - graph_data.feat_mu.numpy()) / graph_data.feat_sd.numpy()
    feats = np.clip(feats, -20.0, 20.0)
    dyn = torch.from_numpy(feats.astype(np.float32))
    st = graph_data.static_feats[None].expand(dyn.shape[0], -1, -1)
    return torch.cat([dyn, st], dim=2).contiguous(), ends


def apply_pca(data: Data, n_components: int = 8) -> tuple:
    """Feature dim is 9; PCA is a no-op when dim <= n_components (kept for the pipeline)."""
    X = data.x.numpy().astype(np.float32)
    if X.shape[1] <= n_components:
        print(f"[PCA]   Feature dim={X.shape[1]} <= {n_components} — skipping PCA.")
        return data, X.shape[1]
    print(f"[PCA]   NOTE: dim {X.shape[1]} > {n_components}; PCA would break snapshot features — skipped.")
    return data, X.shape[1]
