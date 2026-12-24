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

from config import SWAT_SENSOR_NAMES, N_SENSORS, SWAT_PHYSICAL_EDGES

def _make_swat_synthetic(n_train: int = 50000, n_test: int = 20000,
                          anomaly_ratio: float = 0.12, seed: int = 42) -> tuple:
    """
    Generates a synthetic SWaT-like multivariate time-series.
    Used when the real SWaT CSV is not available.

    Matches SWaT characteristics:
      - 51 sensor channels with correlated Gaussian base signal
      - 11 attack types: point spike, gradual drift, stuck sensor,
        noise injection, scaling, shift, oscillation, plateau,
        ramp, square wave, dropout
      - Anomaly ratio ~12%

    Returns X_train, X_test, y_test (numpy arrays).
    """
    rng = np.random.default_rng(seed)

    # Correlation matrix among sensors (block structure matching P1–P6)
    C = np.eye(N_SENSORS, dtype=np.float32)
    blocks = [(0,5),(5,16),(16,25),(25,34),(34,48),(48,51)]
    for s, e in blocks:
        for i in range(s, e):
            for j in range(s, e):
                if i != j:
                    C[i, j] = 0.7 * rng.random()
    # Make positive definite
    C = C @ C.T
    C = C / C.max()
    np.fill_diagonal(C, 1.0)

    L = np.linalg.cholesky(C + 1e-3 * np.eye(N_SENSORS))

    def make_normal(n):
        z = rng.standard_normal((n, N_SENSORS)).astype(np.float32)
        return (z @ L.T) * 0.3 + np.linspace(0.3, 0.7, N_SENSORS)

    X_train = make_normal(n_train)
    X_test  = make_normal(n_test)
    y_test  = np.zeros(n_test, dtype=np.int64)

    # Inject 11 attack types
    n_anom   = int(n_test * anomaly_ratio)
    seg_len  = max(50, n_anom // 11)
    attacked = set()

    attack_types = [
        "point_spike", "gradual_drift", "stuck_sensor", "noise_injection",
        "scaling", "shift", "oscillation", "plateau", "ramp",
        "square_wave", "dropout",
    ]
    for k, atype in enumerate(attack_types):
        while True:
            start = rng.integers(seg_len, n_test - seg_len)
            if start not in attacked:
                break
        end = min(start + seg_len, n_test)
        for t in range(start, end):
            attacked.add(t)
        y_test[start:end] = 1

        # Sensor channel(s) targeted
        sensor = rng.integers(0, N_SENSORS)
        t = np.arange(end - start, dtype=np.float32)

        if atype == "point_spike":
            idx = rng.integers(start, end, size=5)
            X_test[idx, sensor] += rng.uniform(3, 6, size=5) * X_test[idx, sensor].std()
        elif atype == "gradual_drift":
            X_test[start:end, sensor] += np.linspace(0, 2.5, end - start)
        elif atype == "stuck_sensor":
            val = float(X_test[start, sensor])
            X_test[start:end, sensor] = val
        elif atype == "noise_injection":
            X_test[start:end, sensor] += rng.normal(0, 1.5, size=end-start)
        elif atype == "scaling":
            X_test[start:end, sensor] *= rng.uniform(2.5, 4.0)
        elif atype == "shift":
            X_test[start:end, sensor] += rng.uniform(1.5, 3.0)
        elif atype == "oscillation":
            X_test[start:end, sensor] += 1.5 * np.sin(2 * np.pi * t / 20)
        elif atype == "plateau":
            X_test[start:end, sensor] = float(np.percentile(X_test[:, sensor], 95))
        elif atype == "ramp":
            X_test[start:end, sensor] += np.linspace(0, 3.0, end - start)
        elif atype == "square_wave":
            X_test[start:end, sensor] += 2.0 * (((t // 25) % 2).astype(float))
        elif atype == "dropout":
            X_test[start:end, sensor] = 0.0

    print(
        f"[Data]  SWaT synthetic  "
        f"Train={n_train:,}  Test={n_test:,}  "
        f"Anomalies={y_test.sum():,}  "
        f"Ratio={y_test.mean():.3f}"
    )
    return X_train, X_test, y_test


def _extract_swat_arrays(df: pd.DataFrame, default_label: int | None = None) -> tuple:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    label_col = None
    for cand in ["Normal/Attack", "label", "Label", "Attack"]:
        if cand in df.columns:
            label_col = cand
            break

    if label_col is None:
        if default_label is None:
            raise ValueError(
                f"Cannot find label column. Available: {list(df.columns)[:10]}"
            )
        labels = np.full(len(df), int(default_label), dtype=np.int64)
    else:
        labels = (df[label_col].astype(str).str.strip().str.lower() == "attack").astype(np.int64).values

    drop_cols = [c for c in [label_col, "Timestamp", "timestamp"] if c]
    feat_cols = [
        c for c in df.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feat_cols].astype(np.float32).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, labels, feat_cols


def _load_swat_csv_pair(normal_csv: str, attack_csv: str) -> tuple:
    print(f"[Data]  Loading SWaT normal train from {normal_csv} ...")
    df_norm = pd.read_csv(normal_csv, low_memory=False)
    X_train, _, feat_train = _extract_swat_arrays(df_norm, default_label=0)

    print(f"[Data]  Loading SWaT attack test from {attack_csv} ...")
    df_attack = pd.read_csv(attack_csv, low_memory=False)
    X_test, y_test, feat_test = _extract_swat_arrays(df_attack)

    if feat_train != feat_test:
        raise ValueError(
            "Normal and attack CSV feature columns do not match after cleaning."
        )
    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "The attack/test CSV has only one label class. Use the official SWaT "
            "attack CSV with both Normal and Attack rows; a file containing only "
            "attack rows cannot produce precision/recall/F1/ROC-AUC."
        )

    print(
        f"[Data]  SWaT real CSV pair  "
        f"Train={len(X_train):,}  Test={len(X_test):,}  Sensors={X_train.shape[1]}  "
        f"Test anomalies={y_test.sum():,}  Ratio={y_test.mean():.3f}"
    )
    return X_train, X_test, y_test


def _load_swat_csv(csv_path: str) -> tuple:
    """
    Loads the real SWaT dataset from the iTrust-provided CSV.
    Handles both 'SWaT_Dataset_Normal_v0.csv' + 'SWaT_Dataset_Attack_v0.csv'
    as a single combined file, or the attack file alone.
    """
    print(f"[Data]  Loading SWaT from {csv_path} ...")
    df = pd.read_csv(csv_path, low_memory=False)
    X, labels, _ = _extract_swat_arrays(df)

    print(
        f"[Data]  SWaT real CSV  "
        f"Samples={len(X):,}  Sensors={X.shape[1]}  "
        f"Anomalies={labels.sum():,}  Ratio={labels.mean():.3f}"
    )

    if len(np.unique(labels)) < 2:
        raise ValueError(
            "The provided SWaT CSV has only one label class "
            f"({labels.sum():,} attacks out of {len(labels):,} rows). "
            "Please provide the official attack CSV with both Normal and Attack "
            "rows, or pass --normal_csv plus an attack/test CSV that still "
            "contains both label classes."
        )

    # Split: last 40% as test (matching iTrust protocol)
    split = int(len(X) * 0.6)
    if len(np.unique(labels[split:])) < 2:
        raise ValueError(
            "The test split contains only one label class, so SWaT metrics are "
            "undefined. Use a combined official file or provide a correct "
            "normal/train and mixed attack/test split."
        )
    return X[:split], X[split:], labels[split:]


def load_swat(swat_csv: str | None = None,
              normal_csv: str | None = None,
              window: int = 10, stride: int = 5,
              n_train_synth: int = 50000,
              n_test_synth: int = 20000) -> dict:
    """
    Main SWaT loader. Returns a dict with everything needed downstream.

    Windowing: aggregate every `window` consecutive time-steps into one
    graph snapshot (one "node-feature" vector per sensor).
    This is the standard aggregation used by GDN / GTA on SWaT.

    Returns
    -------
    {
      "X_train"     : np.ndarray [T_train, 51]
      "X_test"      : np.ndarray [T_test,  51]
      "y_test"      : np.ndarray [T_test]   0/1
      "edge_index"  : torch.LongTensor [2, E]
      "sensor_names": list[str]
      "n_sensors"   : 51
    }
    """
    if normal_csv and swat_csv and os.path.exists(normal_csv) and os.path.exists(swat_csv):
        X_train, X_test, y_test = _load_swat_csv_pair(normal_csv, swat_csv)
    elif swat_csv and os.path.exists(swat_csv):
        X_train, X_test, y_test = _load_swat_csv(swat_csv)
    else:
        if swat_csv:
            print(f"[Data]  {swat_csv} not found — using synthetic SWaT.")
        X_train, X_test, y_test = _make_swat_synthetic(n_train_synth, n_test_synth)

    # Normalise per sensor using training statistics
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    # Build physical edge_index (bidirectional)
    edges = SWAT_PHYSICAL_EDGES
    row = [a for a, b in edges] + [b for a, b in edges]
    col = [b for a, b in edges] + [a for a, b in edges]
    edge_index = torch.tensor([row, col], dtype=torch.long)
    # Remove duplicates
    edge_index = torch.unique(edge_index, dim=1)

    print(f"[Data]  Sensor graph: {N_SENSORS} nodes, {edge_index.shape[1]} edges")

    return {
        "X_train"     : X_train,
        "X_test"      : X_test,
        "y_test"      : y_test,
        "edge_index"  : edge_index,
        "sensor_names": SWAT_SENSOR_NAMES,
        "n_sensors"   : N_SENSORS,
        "scaler"      : scaler,
    }


# ══════════════════════════════════════════════════════════════════
# STEP 2 — TEMPORAL GRAPH CONSTRUCTION (TGN-style)
# ══════════════════════════════════════════════════════════════════
