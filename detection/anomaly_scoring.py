import os, sys, json, argparse, time, warnings, platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, roc_curve, precision_recall_curve, confusion_matrix)
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj
from torch_geometric.nn import GCNConv, GATConv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


def make_node_scores_from_timeseries(model, swat_data: dict,
                                      graph_data: Data, device: str,
                                      split: str = "test",
                                      score_min: float | None = None,
                                      score_max: float | None = None,
                                      normalize: bool = True) -> np.ndarray:
    """
    Maps per-node (sensor) anomaly scores to per-timestep scores.

    Strategy: slide a window over the test time-series.
    At each timestep t, update the node features with statistics from
    the local window [t-window_half : t+window_half], run the model,
    average the anomaly scores across all 51 sensors.
    This gives a scalar anomaly score per timestep.

    For efficiency, we:
      1. Precompute the per-node score from the static graph (one forward pass).
      2. For each test timestep, compute the Mahalanobis distance between
         the current sensor reading and the training mean/std.
      3. Combine: final_score(t) = α * node_anom_score[sensor] + (1-α) * mahal(t)
         where sensor = argmax(mahal(t))  ← most deviated sensor at time t.
    """
    model.eval()
    x        = graph_data.x.to(device)
    edge_idx = graph_data.edge_index.to(device)

    with torch.no_grad():
        node_scores = model.anomaly_score(x, edge_idx).cpu().numpy()  # [51]

    X_eval   = swat_data["X_train"] if split == "train" else swat_data["X_test"]
    X_train  = swat_data["X_train"]

    mu       = X_train.mean(axis=0)
    sigma    = X_train.std(axis=0) + 1e-8
    med      = np.median(X_train, axis=0)
    mad      = np.median(np.abs(X_train - med), axis=0) * 1.4826 + 1e-8

    # Sensor-amplitude evidence. Max/top-k are important for SWaT because many
    # attacks are localized to one actuator/sensor and get lost in an average.
    z_std = np.abs((X_eval - mu) / sigma)
    z_rob = np.abs((X_eval - med) / mad)
    top3_std = np.sort(z_std, axis=1)[:, -3:].mean(axis=1)
    amp_score = 0.55 * z_std.max(axis=1) + 0.25 * top3_std + 0.20 * z_rob.max(axis=1)

    # Temporal-change evidence catches abrupt valve/pump changes and oscillation.
    d_train = np.diff(X_train, axis=0)
    d_eval = np.diff(X_eval, axis=0, prepend=X_eval[:1])
    d_mu = d_train.mean(axis=0)
    d_sigma = d_train.std(axis=0) + 1e-8
    diff_score = np.abs((d_eval - d_mu) / d_sigma).max(axis=1)

    # Stuck/dropout evidence: compare rolling sensor variation against the
    # normal per-sensor variation. This is deliberately capped to avoid letting
    # low-variance normal stretches dominate.
    roll_window = 25
    roll_std = pd.DataFrame(X_eval).rolling(
        roll_window, min_periods=max(3, roll_window // 4)
    ).std().bfill().fillna(0.0).values
    low_var = np.maximum(0.0, (0.20 * sigma[None, :] - roll_std) / (0.20 * sigma[None, :] + 1e-8))
    stuck_score = np.clip(low_var.max(axis=1), 0.0, 3.0)

    # Keep the learned graph model in the score, but use it as a prior instead
    # of letting it suppress localized time-series anomalies.
    weights = node_scores - node_scores.min()
    weights = weights / (weights.sum() + 1e-8)
    graph_score = (z_std * weights[None, :]).sum(axis=1)

    ts_scores = (
        0.50 * amp_score +
        0.25 * diff_score +
        0.15 * stuck_score +
        0.10 * graph_score
    )

    # Smooth very lightly so event metrics do not fragment continuous attacks.
    ts_scores = pd.Series(ts_scores).rolling(5, min_periods=1, center=True).mean().values
    if not normalize:
        return ts_scores.astype(np.float32)
    if score_min is None:
        score_min = float(ts_scores.min())
    if score_max is None:
        score_max = float(ts_scores.max())
    ts_scores = (ts_scores - score_min) / (score_max - score_min + 1e-8)
    return ts_scores.astype(np.float32)


# ══════════════════════════════════════════════════════════════════
# GROUND-TRUTH ANOMALY SENSORS (hallucination experiment)
# ══════════════════════════════════════════════════════════════════
def get_ground_truth_anomaly_sensors(
    swat_data: dict,
    z_thresh: float = 3.0,
    min_attack_fraction: float = 0.05
) -> dict:
    """
    Derive ground-truth anomalous sensors from real SWaT attack timesteps.

    A sensor is considered genuinely anomalous when its absolute z-score
    relative to the normal-training distribution is >= z_thresh during at
    least min_attack_fraction of the real attack timesteps.

    Parameters
    ----------
    swat_data : dict
        Loaded SWaT data containing X_train, X_test, y_test and sensor_names.

    z_thresh : float
        Z-score threshold used to identify abnormal sensor readings.

    min_attack_fraction : float
        Minimum fraction of attack timesteps during which a sensor must exceed
        z_thresh to be included in the ground-truth anomalous-sensor set.

    Returns
    -------
    dict
        sensor_indices      : indices of ground-truth anomalous sensors
        sensor_names        : names of ground-truth anomalous sensors
        per_sensor_hits     : number of attack timesteps exceeding z_thresh
        per_sensor_fraction : fraction of attack timesteps exceeding z_thresh
        z_thresh             : z-score threshold
        min_attack_fraction  : minimum required attack fraction
        n_attack_steps       : number of real attack timesteps
    """

    X_train = swat_data["X_train"]
    X_test = swat_data["X_test"]
    y_test = swat_data["y_test"]
    sensor_names = swat_data["sensor_names"]

    # --------------------------------------------------------------
    # 1. Find real attack timesteps from the SWaT labels
    # --------------------------------------------------------------
    attack_idx = np.where(y_test == 1)[0]

    if attack_idx.size == 0:
        print(
            "  [Ground-truth] No real attack timesteps in y_test; "
            "ground-truth anomalous-sensor set is empty."
        )

        return {
            "sensor_indices": [],
            "sensor_names": [],
            "per_sensor_hits": {},
            "per_sensor_fraction": {},
            "z_thresh": z_thresh,
            "min_attack_fraction": min_attack_fraction,
            "n_attack_steps": 0,
        }

    # --------------------------------------------------------------
    # 2. Normal-training statistics
    # --------------------------------------------------------------
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-8

    # --------------------------------------------------------------
    # 3. Calculate absolute z-score for every sensor at every
    #    real attack timestep
    # --------------------------------------------------------------
    z = np.abs(
        (X_test[attack_idx] - mu) / sigma
    )

    # --------------------------------------------------------------
    # 4. Determine which readings exceed the anomaly threshold
    # --------------------------------------------------------------
    over = z >= z_thresh

    # Number of attack timesteps where each sensor was abnormal
    hit_counts = over.sum(axis=0)

    # Fraction of real attack timesteps where each sensor was abnormal
    hit_fractions = hit_counts / float(attack_idx.size)

    # --------------------------------------------------------------
    # 5. Require the sensor to be abnormal during a meaningful
    #    fraction of the attack period
    # --------------------------------------------------------------
    selected = np.where(
        hit_fractions >= min_attack_fraction
    )[0]

    sensor_indices = sorted(int(i) for i in selected)

    sensor_names_out = [
        sensor_names[i]
        for i in sensor_indices
    ]

    per_sensor_hits = {
        int(i): int(hit_counts[i])
        for i in sensor_indices
    }

    per_sensor_fraction = {
        int(i): float(hit_fractions[i])
        for i in sensor_indices
    }

    print(
        f"  [Ground-truth] {len(sensor_indices)}/{len(sensor_names)} "
        f"sensors exceeded z>={z_thresh} during at least "
        f"{min_attack_fraction * 100:.1f}% of the "
        f"{attack_idx.size} real attack timesteps."
    )

    if sensor_names_out:
        print(
            "  [Ground-truth] Sensors: "
            + ", ".join(sensor_names_out)
        )
    else:
        print(
            "  [Ground-truth] No sensors satisfied the "
            "z-score + attack-fraction criterion."
        )

    return {
        "sensor_indices": sensor_indices,
        "sensor_names": sensor_names_out,
        "per_sensor_hits": per_sensor_hits,
        "per_sensor_fraction": per_sensor_fraction,
        "z_thresh": z_thresh,
        "min_attack_fraction": min_attack_fraction,
        "n_attack_steps": int(attack_idx.size),
    }


# ══════════════════════════════════════════════════════════════════
# GAP FIX 1 — PCA (much smaller for SWaT: 9 dims already, no PCA needed)
# ══════════════════════════════════════════════════════════════════
def threshold_from_train_scores(train_scores, quantile: float = 0.995) -> float:
    train_scores = np.asarray(train_scores, dtype=np.float32)
    train_scores = train_scores[np.isfinite(train_scores)]
    if train_scores.size == 0:
        raise ValueError("Cannot derive threshold: train scores are empty/non-finite.")
    return float(np.quantile(train_scores, quantile))


def _point_adjust(labels, scores):
    """
    Point-adjust protocol: if any timestep within an anomaly segment
    is detected (score > threshold), all timesteps in that segment
    are counted as detected. Standard for SWaT time-series evaluation.
    """
    # Just returns labels/scores as-is; actual PA applied inside metric loop
    # (simplified version — full PA requires segment detection which needs threshold)
    return labels.copy(), scores.copy()


