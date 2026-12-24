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


def compute_detection_metrics(ts_scores, labels, model_name="Model",
                               threshold=None, point_adjust=False,
                               tune_threshold=False):
    """
    Pre, Rec, F1, ROC-AUC, AP — matching all uploaded papers.
    Threshold: point-adjust (PA) method standard in time-series AD papers.
    """
    labels = np.asarray(labels).astype(int)
    ts_scores = np.asarray(ts_scores, dtype=np.float32)

    auc = roc_auc_score(labels, ts_scores)
    ap  = average_precision_score(labels, ts_scores)

    # Best threshold by F1 on test set (standard for SWaT evaluation)
    best_min_len, best_merge_gap = 2, 12
    if threshold is None and not tune_threshold:
        raise ValueError("A fixed threshold is required when tune_threshold=False.")
    if tune_threshold:
        thresholds = np.unique(np.quantile(ts_scores, np.linspace(0.50, 0.999, 160)))
        best_f1, best_pre, best_thr = 0.0, 0.0, 0.5
        for thr in thresholds:
            preds_raw = (ts_scores >= thr).astype(int)
            for min_len in (1, 5, 10, 20):
                for merge_gap in (0, 5, 12):
                    preds = _postprocess_predictions(preds_raw, min_len=min_len, merge_gap=merge_gap)
                    if point_adjust:
                        preds = _point_adjust_predictions(labels, preds)
                    f = f1_score(labels, preds, zero_division=0)
                    p = precision_score(labels, preds, zero_division=0)
                    if (f, p) > (best_f1, best_pre):
                        best_f1, best_pre, best_thr = f, p, thr
                        best_min_len, best_merge_gap = min_len, merge_gap
        threshold = best_thr

    preds_raw = (ts_scores >= threshold).astype(int)
    if tune_threshold:
        preds = _postprocess_predictions(preds_raw, min_len=best_min_len, merge_gap=best_merge_gap)
    else:
        preds = preds_raw
    if point_adjust:
        preds = _point_adjust_predictions(labels, preds)
    pre   = precision_score(labels, preds, zero_division=0)
    rec   = recall_score(labels, preds, zero_division=0)
    f1    = f1_score(labels, preds, zero_division=0)
    # F2 is reported because missed attacks are more costly than false alarms
    # in an industrial control system.
    f2    = (5 * pre * rec / (4 * pre + rec)) if (4 * pre + rec) else 0.0

    # Precision@K
    K      = int(labels.sum())
    prec_k = labels[np.argsort(ts_scores)[::-1][:K]].mean() if K > 0 else 0.0

    m = {
        "model"      : model_name,
        "Pre"        : round(float(pre) * 100, 2),
        "Rec"        : round(float(rec) * 100, 2),
        "F1"         : round(float(f1)  * 100, 2),
        "F2"         : round(float(f2)  * 100, 2),
        "ROC-AUC"    : round(float(auc), 4),
        "AP"         : round(float(ap),  4),
        "Prec@K"     : round(float(prec_k), 4),
        "threshold"  : round(float(threshold), 4),
        "min_len"    : int(best_min_len),
        "merge_gap"  : int(best_merge_gap),
        "point_adjust": bool(point_adjust),
        "tuned"       : bool(tune_threshold),
    }
    print(f"\n  ┌─ {model_name} (SWaT) ─────────────────────────")
    for k, v in m.items():
        if k not in ("model", "threshold"):
            print(f"  │  {k:<12} {v}")
    print(f"  └{'─'*44}")
    return m


def _events_from_binary(arr):
    events = []
    in_event, start = False, 0
    for i, v in enumerate(np.asarray(arr).astype(int)):
        if v == 1 and not in_event:
            in_event, start = True, i
        elif v == 0 and in_event:
            events.append((start, i - 1))
            in_event = False
    if in_event:
        events.append((start, len(arr) - 1))
    return events


def _postprocess_predictions(preds, min_len: int = 1, merge_gap: int = 0):
    preds = np.asarray(preds).astype(int)
    out = np.zeros_like(preds)
    events = _events_from_binary(preds)
    if not events:
        return out

    merged = []
    for start, end in events:
        if merged and start - merged[-1][1] - 1 <= merge_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    for start, end in merged:
        if end - start + 1 >= min_len:
            out[start:end + 1] = 1
    return out


def _point_adjust_predictions(labels, preds):
    labels = np.asarray(labels).astype(int)
    adjusted = np.asarray(preds).astype(int).copy()
    for start, end in _events_from_binary(labels):
        if adjusted[start:end + 1].any():
            adjusted[start:end + 1] = 1
    return adjusted


# ── 6b: Event-aware metrics (eTaP, eTaR, eTaF1) ─────────────────
def compute_etaf1(labels, scores, threshold=None):
    """
    Event-aware Precision/Recall/F1 (eTaP, eTaR, eTaF1).
    NOTE: this is an EVENT-OVERLAP precision/recall/F1 (an event counts as detected when ANY single
    predicted timestamp overlaps it).  It is NOT the official eTaPR of Hwang et al. (CIKM 2019).

    An "event" = contiguous block of anomalous timesteps (attack episode).
    eTaP: fraction of detected events that are real.
    eTaR: fraction of real events that are detected.
    eTaF1: harmonic mean.

    Detection criterion: any timestep in the event has score > threshold.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float32)

    # Extract events from labels and predictions
    true_events = _events_from_binary(labels)
    if not true_events:
        return {"eTaP": 0.0, "eTaR": 0.0, "eTaF1": 0.0, "n_true_events": 0}

    def overlap(e1, e2):
        return max(0, min(e1[1], e2[1]) - max(e1[0], e2[0]) + 1)

    def score_event_preds(preds):
        pred_events = _events_from_binary(preds)
        if not pred_events:
            return 0.0, 0.0, 0.0, pred_events
        detected = sum(
            1 for te in true_events
            if any(overlap(te, pe) > 0 for pe in pred_events)
        )
        eta_r = detected / len(true_events)
        true_positives = sum(
            1 for pe in pred_events
            if any(overlap(pe, te) > 0 for te in true_events)
        )
        eta_p = true_positives / len(pred_events)
        eta_f1 = (2 * eta_p * eta_r / (eta_p + eta_r)) if (eta_p + eta_r) > 0 else 0.0
        return eta_p, eta_r, eta_f1, pred_events

    if threshold is not None:
        preds = (scores >= float(threshold)).astype(int)
        eta_p, eta_r, eta_f1, pred_events = score_event_preds(preds)
        result = {
            "eTaP"          : round(float(eta_p)  * 100, 2),
            "eTaR"          : round(float(eta_r)  * 100, 2),
            "eTaF1"         : round(float(eta_f1) * 100, 2),
            "n_true_events" : int(len(true_events)),
            "n_pred_events" : int(len(pred_events)),
            "threshold"     : round(float(threshold), 4),
            "min_len"       : 1,
            "merge_gap"     : 0,
            "tuned"         : False,
        }
        print(f"  [Event-F1 (overlap)]  eTaP={result['eTaP']:.2f}%  "
              f"eTaR={result['eTaR']:.2f}%  "
              f"eTaF1={result['eTaF1']:.2f}%  "
              f"(true_events={result['n_true_events']}  pred_events={result['n_pred_events']})")
        return result

    # Optional exploratory mode only. Do not use this for headline results,
    # because it tunes directly on test labels.
    candidate_thresholds = np.unique(np.quantile(scores, np.linspace(0.70, 0.999, 60)))

    best = (0.0, 0.0, 0.0, [], float(threshold) if threshold is not None else 0.5, 2, 12)
    for thr in candidate_thresholds:
        raw = (scores >= thr).astype(int)
        for min_len in (2, 10, 25):
            for merge_gap in (25, 75, 150, 300):
                preds = _postprocess_predictions(raw, min_len=min_len, merge_gap=merge_gap)
                eta_p, eta_r, eta_f1, pred_events = score_event_preds(preds)
                if eta_f1 > best[2]:
                    best = (eta_p, eta_r, eta_f1, pred_events, float(thr), min_len, merge_gap)

    eTaP, eTaR, eTaF1, pred_events, threshold, min_len, merge_gap = best

    result = {
        "eTaP"          : round(float(eTaP)  * 100, 2),
        "eTaR"          : round(float(eTaR)  * 100, 2),
        "eTaF1"         : round(float(eTaF1) * 100, 2),
        "n_true_events" : int(len(true_events)),
        "n_pred_events" : int(len(pred_events)),
        "threshold"     : round(float(threshold), 4),
        "min_len"       : int(min_len),
        "merge_gap"     : int(merge_gap),
        "tuned"         : True,
    }
    print(f"  [Event-F1 (overlap)]  eTaP={result['eTaP']:.2f}%  "
          f"eTaR={result['eTaR']:.2f}%  "
          f"eTaF1={result['eTaF1']:.2f}%  "
          f"(true_events={result['n_true_events']}  pred_events={result['n_pred_events']})")
    return result


# ── 6c: Faithfulness metrics ──────────────────────────────────────


# ── Extra diagnostics for the paper (point-wise vs event-level gap, threshold sensitivity) ──
def event_coverage(labels, scores, threshold):
    """Per true event: fraction of its timestamps predicted anomalous at `threshold`."""
    labels = np.asarray(labels).astype(int); preds = (np.asarray(scores) >= float(threshold)).astype(int)
    cov = []
    for s_, e_ in _events_from_binary(labels):
        cov.append(float(preds[s_:e_ + 1].mean()))
    if not cov:
        return {"n_events": 0}
    cov = np.array(cov)
    return {"n_events": int(len(cov)), "mean_coverage": round(float(cov.mean()), 4),
            "median_coverage": round(float(np.median(cov)), 4),
            "events_detected_any_overlap": int((cov > 0).sum()),
            "events_covered_ge_50pct": int((cov >= 0.5).sum()),
            "per_event_coverage": [round(float(c), 4) for c in cov]}


def threshold_sensitivity(ts_scores, labels, train_scores, quantiles=(0.95, 0.99, 0.995, 0.999, 0.9995)):
    """Thresholds come from TRAIN scores only (no test-label tuning); test metrics are reported per quantile."""
    rows = []
    for q in quantiles:
        thr = float(np.quantile(np.asarray(train_scores, dtype=np.float32), q))
        preds = (np.asarray(ts_scores) >= thr).astype(int)
        lab = np.asarray(labels).astype(int)
        p = precision_score(lab, preds, zero_division=0); r = recall_score(lab, preds, zero_division=0)
        f = f1_score(lab, preds, zero_division=0)
        ev = compute_etaf1_quiet(lab, ts_scores, thr)
        rows.append({"train_quantile": q, "threshold": round(thr, 4), "Pre": round(p * 100, 2),
                     "Rec": round(r * 100, 2), "F1": round(f * 100, 2), "EventF1_overlap": ev})
    return rows


def compute_etaf1_quiet(labels, scores, threshold):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_etaf1(labels, scores, threshold=threshold)["eTaF1"]
