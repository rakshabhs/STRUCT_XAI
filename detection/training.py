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


def train_model_v2(
    model, data, n_epochs=500, lr=1e-3, weight_decay=1e-5,
    warmup_ratio=0.10, patience=50, min_delta=1e-5,
    device="cpu", verbose=True, log_every=50,
):
    """
    Warmup + cosine decay LR + EMA-normalised loss + early stopping.
    Identical to gap_fix2_training.py — NOT changed.
    """
    model = model.to(device)
    x     = data.x.to(device)
    ei    = data.edge_index.to(device)

    optimizer     = torch.optim.Adam(model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
    warmup_epochs = max(1, int(n_epochs * warmup_ratio))

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        p = (epoch - warmup_epochs) / max(1, n_epochs - warmup_epochs)
        return max(1e-6 / lr, 0.5 * (1.0 + np.cos(np.pi * p)))

    scheduler    = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema_gen      = None
    ema_con      = None
    ema_alpha    = 0.98
    best_loss    = float("inf")
    best_weights = None
    patience_cnt = 0
    losses       = []
    name         = model.__class__.__name__

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()

        out = model.forward(x, ei)
        if len(out) == 5 and hasattr(model, "gen_decoder"):
            x_recon, feat_mask, z_node, z_neigh, _ = out
            loss_gen = ((x_recon - x) ** 2 * feat_mask).sum(dim=1).mean()
            z_a  = F.normalize(z_node, dim=1)
            z_b  = F.normalize(z_neigh, dim=1)
            sim  = (z_a * z_b).sum(dim=1) / model.temperature
            neg  = (z_a @ z_b.T) / model.temperature
            loss_con = (-sim + torch.logsumexp(neg, dim=1)).mean()
            lg = loss_gen.item(); lc = loss_con.item()
            if ema_gen is None:
                ema_gen, ema_con = lg, lc
            else:
                ema_gen = ema_alpha * ema_gen + (1 - ema_alpha) * lg
                ema_con = ema_alpha * ema_con + (1 - ema_alpha) * lc
            loss = loss_gen / (abs(ema_gen) + 1e-8) + loss_con / (abs(ema_con) + 1e-8)
        else:
            loss = model.loss(x, ei)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        losses.append(loss_val)

        if loss_val < best_loss - min_delta:
            best_loss    = loss_val
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                if verbose:
                    print(f"  [{name}]  Early stop @ epoch {epoch} "
                          f"(best loss={best_loss:.6f})")
                break

        if verbose and epoch % log_every == 0:
            print(f"  [{name}]  epoch {epoch:>4d}/{n_epochs}  "
                  f"loss={loss_val:.6f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                  f"grad={grad_norm:.3f}")

    if best_weights is not None:
        model.load_state_dict(best_weights)
        if verbose:
            print(f"  [{name}]  Best weights restored (loss={best_loss:.6f})")
    return losses


# ══════════════════════════════════════════════════════════════════
# STEP 4 + GAP FIX 3 — Multi-restart GNNExplainer
# ══════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════
# Snapshot training (paper pipeline): mini-batches of graph snapshots G_t
# ══════════════════════════════════════════════════════════════════
def train_on_snapshots(model, X_snap, edge_index, n_epochs=300, lr=1e-3, weight_decay=1e-5,
                       batch_size=32, steps_per_epoch=20, warmup_ratio=0.10, patience=50,
                       min_delta=1e-5, device="cpu", verbose=True, log_every=50, seed=0):
    """Train on normal-operation snapshots. One 'epoch' = `steps_per_epoch` random
    mini-batches of `batch_size` snapshots.  Warm-up + cosine LR, grad-clip 1.0,
    early stopping on the epoch-mean loss, best weights restored."""
    model = model.to(device)
    X_snap = X_snap.to(device); ei = edge_index.to(device)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    warm = max(1, int(n_epochs * warmup_ratio))

    def lr_lambda(ep):
        if ep < warm:
            return float(ep + 1) / float(warm)
        p = (ep - warm) / max(1, n_epochs - warm)
        return max(1e-6 / lr, 0.5 * (1.0 + np.cos(np.pi * p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best, best_w, bad, hist = float("inf"), None, 0, []
    name = model.__class__.__name__
    n = X_snap.shape[0]
    for epoch in range(1, n_epochs + 1):
        model.train(); ep_loss = 0.0
        for _ in range(steps_per_epoch):
            idx = torch.randint(0, n, (min(batch_size, n),), generator=g).to(device)
            opt.zero_grad()
            loss = model.batch_loss(X_snap[idx], ei)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ep_loss += loss.item()
        sched.step()
        ep_loss /= steps_per_epoch; hist.append(ep_loss)
        if ep_loss < best - min_delta:
            best, bad = ep_loss, 0
            best_w = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose: print(f"  [{name}]  Early stop @ epoch {epoch} (best={best:.6f})")
                break
        if verbose and epoch % log_every == 0:
            print(f"  [{name}]  epoch {epoch:>4d}/{n_epochs}  loss={ep_loss:.6f}  "
                  f"lr={opt.param_groups[0]['lr']:.2e}")
    if best_w is not None:
        model.load_state_dict(best_w)
        if verbose: print(f"  [{name}]  Best weights restored (loss={best:.6f})")
    return hist


@torch.no_grad()
def score_snapshots(model, X_snap, edge_index, device="cpu", batch=256):
    """Raw node scores for every snapshot -> np.ndarray [W, N]."""
    model.eval(); ei = edge_index.to(device); out = []
    for s in range(0, X_snap.shape[0], batch):
        out.append(model.raw_score_batch(X_snap[s:s + batch].to(device), ei).cpu())
    return torch.cat(out).numpy()
