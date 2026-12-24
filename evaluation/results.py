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


SOTA_SWAT = [
    {"model": "ICS-AD [17]",      "Pre": 95.6, "Rec": 85.2, "F1": 90.1, "eTaF1": 75.6, "source": "Image 1"},
    {"model": "USAD [18]",        "Pre": 97.9, "Rec": 67.7, "F1": 80.0, "eTaF1": 62.4, "source": "Image 1"},
    {"model": "OmniAnomaly [19]", "Pre": 88.0, "Rec": 72.3, "F1": 79.4, "eTaF1": 79.9, "source": "Image 1"},
    {"model": "MSCRED [20]",      "Pre": 95.5, "Rec": 52.4, "F1": 67.7, "eTaF1": 49.7, "source": "Image 1"},
    {"model": "VAE-LSTM [21]",    "Pre": 89.5, "Rec": 65.8, "F1": 75.8, "eTaF1": 47.8, "source": "Image 1"},
    {"model": "GDN [22]",         "Pre": 96.4, "Rec": 81.1, "F1": 88.1, "eTaF1": 79.8, "source": "Image 1"},
    {"model": "MTAD-GAT [23]",    "Pre": 98.1, "Rec": 75.3, "F1": 85.2, "eTaF1": 66.6, "source": "Image 1"},
    {"model": "GTA [24]",         "Pre": 94.8, "Rec": 89.4, "F1": 92.0, "eTaF1": 84.1, "source": "Image 1"},
    {"model": "LLMTIME [25]",     "Pre": 58.9, "Rec": 60.6, "F1": 59.7, "eTaF1": 64.2, "source": "Image 1"},
    {"model": "SigLlm [26]",      "Pre": 53.1, "Rec": 74.7, "F1": 62.1, "eTaF1": 54.2, "source": "Image 1"},
    {"model": "JumpStarter [27]", "Pre": 86.1, "Rec": 79.7, "F1": 82.8, "eTaF1": 80.6, "source": "Image 1"},
    {"model": "GeCos [36]",       "Pre": 94.8, "Rec": 79.0, "F1": 86.2, "eTaF1": 70.2, "source": "Image 1"},
    {"model": "IstGPT",           "Pre": 97.7, "Rec": 92.6, "F1": 95.1, "eTaF1": 86.7, "source": "Image 1"},
    {"model": "[VERIFY] 65.8/83.1/73.4 row", "Pre": 65.8, "Rec": 83.1, "F1": 73.4, "eTaF1": None, "source": "unverified: ISTGPT ChatGPT-3.5 backend?"},
    {"model": "[VERIFY] 97.7/92.6/95.1 row", "Pre": 97.7, "Rec": 92.6, "F1": 95.1, "eTaF1": None, "source": "unverified: ISTGPT ChatGPT-4o backend?"},
]

def print_comparison_table(our_results, faith=None, expl_auc=None, halluc=None):
    all_rows = SOTA_SWAT + our_results
    print(f"\n  {'='*80}")
    print(f"  Comparison on SWaT — baseline rows copied from papers; rows marked [VERIFY] must be checked against the source")
    print(f"  {'='*80}")
    hdr = f"  {'Model':<22} {'Pre%':>6} {'Rec%':>6} {'F1%':>6} {'ROC-AUC':>8} {'eTaF1%':>8} {'Fid+':>6} {'Halluc':>7}"
    print(hdr)
    print(f"  {'─'*80}")
    for r in all_rows:
        eta = f"{r['eTaF1']:.1f}" if r.get("eTaF1") else "  —  "
        auc = f"{r.get('ROC-AUC','—'):>8}" if r.get("ROC-AUC") else "       —"
        print(f"  {r['model']:<22} "
              f"{r['Pre']:>6.1f} {r['Rec']:>6.1f} {r['F1']:>6.1f} "
              f"{auc} {eta:>8}   —      —")
    print(f"  {'─'*80}")
    print(f"  (StructXAI cols above show our results with Fid+/Halluc filled in)")
    if our_results:
        for r in our_results:
            fd  = f"{faith['Fidelity+_mean']:.4f}" if faith else "TBD"
            hl  = (f"{halluc['hallucination_rate']:.4f}"
                   if halluc and halluc.get("reportable") else "N/R")
            ea  = f"{expl_auc:.4f}" if expl_auc is not None else "TBD"
            print(f"\n  {r['model']:<22} "
                  f"Pre={r['Pre']:.1f}%  Rec={r['Rec']:.1f}%  F1={r['F1']:.1f}%  "
                  f"ROC-AUC={r['ROC-AUC']:.4f}  eTaF1={r.get('eTaF1_val',{}).get('eTaF1','TBD')}%  "
                  f"ExplAUC={ea}  Fid+={fd}  Halluc={hl}")
    print(f"  {'='*80}")

    # LaTeX rows for paper
    print("\n  % LaTeX table rows:")
    for r in our_results:
        fd = f"{faith['Fidelity+_mean']:.4f}" if faith else "\\textemdash"
        hl = (f"{halluc['hallucination_rate']:.4f}"
              if halluc and halluc.get("reportable") else "N/R")
        print(f"  \\textbf{{{r['model']}}} (SWaT) & "
              f"{r['Pre']:.1f} & {r['Rec']:.1f} & {r['F1']:.1f} & "
              f"{r['ROC-AUC']:.4f} & {r.get('eTaF1_val',{}).get('eTaF1','—')} & "
              f"{fd} & {hl} \\\\")


# ── 6f: Plots ─────────────────────────────────────────────────────
