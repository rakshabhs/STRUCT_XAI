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
from config import N_SENSORS, SWAT_PHYSICAL_EDGES, SWAT_SENSOR_NAMES
try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


def save_all_plots(score_dict, labels, losses_dict, faith_dict, out_dir,
                   node_scores_dict=None, graph_data=None, explanations=None):
    """
    Generates all output plots.

    CONFERENCE-READY additions vs original:
      Graph A — SWaT Physical Sensor Graph (constructed from dataset)
                Shows all 51 sensor nodes, physical edges, coloured by
                sub-process stage (P1–P6).  This is Plot 1 requested.
      Graph B — Anomaly Nodes Subgraph
                Shows only the GNNExplainer-extracted explanation subgraph
                for the top anomalous sensor, highlighting anomaly scores
                via a red colour map.  This is Plot 2 requested.
    Both graphs use NetworkX + Matplotlib.
    """
    import matplotlib.patches as mpatches
    colors = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a"]

    # ── helper: mark attack windows on an axis ───────────────────
    def _mark_attacks(ax, lbl):
        ch = np.diff(lbl.astype(int), prepend=0)
        for s in np.where(ch == 1)[0]:
            ea = np.where(ch[s:] == -1)[0]
            e  = s + ea[0] if len(ea) else len(lbl)
            ax.axvspan(s, e, alpha=0.18, color="red", zorder=0)

    # ════════════════════════════════════════════════════════════
    # GRAPH 1 — SWaT Physical Sensor Graph (from dataset)
    # ════════════════════════════════════════════════════════════
    try:
        import networkx as nx

        # Stage colour map (P1–P6)
        STAGE_META = [
            (range(0,   5),  "P1\nRaw water",   "#B5D4F4", "#185FA5"),
            (range(5,  16),  "P2\nChem. dose",  "#C3EAD8", "#085041"),
            (range(16, 25),  "P3\nUltrafilt.",  "#FAE8C8", "#633806"),
            (range(25, 34),  "P4\nDe-chlor.",   "#F7C1C1", "#A32D2D"),
            (range(34, 48),  "P5\nRev. osmosis","#E8D5F5", "#26215C"),
            (range(48, 51),  "P6\nBackwash",    "#D0EEF8", "#0C447C"),
        ]
        node_stage_color = {}
        node_stage_edge  = {}
        for rng, _, fill, edge_c in STAGE_META:
            for n in rng:
                node_stage_color[n] = fill
                node_stage_edge[n]  = edge_c

        G = nx.DiGraph()
        G.add_nodes_from(range(N_SENSORS))
        for a, b in SWAT_PHYSICAL_EDGES:
            G.add_edge(a, b)

        # Hierarchical layout: stages as columns, sensors as rows
        pos = {}
        for si, (rng, _, _, _) in enumerate(STAGE_META):
            nodes_in_stage = list(rng)
            for ki, n in enumerate(nodes_in_stage):
                pos[n] = (si * 2.5,
                          -(ki - len(nodes_in_stage) / 2.0) * 0.55)

        fig, ax = plt.subplots(figsize=(18, 10))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#F8F8F8")
        ax.set_title(
            "StructXAI — SWaT Physical Sensor-Actuator Graph\n"
            "(Nodes = 51 sensors/actuators  |  Edges = physical causal dependencies  |  "
            "Colours = process stages P1→P6)",
            fontsize=12, fontweight="bold", pad=14
        )

        # Draw edges first
        nx.draw_networkx_edges(
            G, pos, ax=ax, alpha=0.45, arrows=True,
            arrowsize=9, edge_color="#888888", width=0.9,
            connectionstyle="arc3,rad=0.12",
        )

        # Draw nodes coloured by stage
        for n in G.nodes():
            nx.draw_networkx_nodes(
                G, pos, ax=ax, nodelist=[n],
                node_color=[node_stage_color[n]],
                edgecolors=[node_stage_edge[n]],
                node_size=420, linewidths=1.2,
            )

        # Sensor labels (small font)
        nx.draw_networkx_labels(
            G, pos, ax=ax,
            labels={n: SWAT_SENSOR_NAMES[n] for n in G.nodes()},
            font_size=6.5, font_weight="bold",
        )

        # Stage column headers
        for si, (rng, label, fill, _) in enumerate(STAGE_META):
            nodes_in_stage = list(rng)
            ys = [pos[n][1] for n in nodes_in_stage]
            ax.text(
                si * 2.5, max(ys) + 0.55, label,
                ha="center", va="bottom", fontsize=9, fontweight="bold",
                color="#333",
                bbox=dict(boxstyle="round,pad=0.3", fc=fill, alpha=0.9, ec="#ccc"),
            )

        # Legend patches
        legend_patches = [
            mpatches.Patch(facecolor=fill, edgecolor=ec, label=lbl.replace("\n", " "))
            for _, lbl, fill, ec in STAGE_META
        ]
        ax.legend(handles=legend_patches, loc="lower right",
                  fontsize=8, title="Sub-processes", title_fontsize=8)
        ax.axis("off")
        plt.tight_layout()
        p1 = os.path.join(out_dir, "GRAPH1_swat_sensor_graph.png")
        plt.savefig(p1, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n  [GRAPH 1]  SWaT physical sensor graph → {p1}")

    except ImportError:
        print("  [GRAPH 1]  Skipped — networkx not installed.")

    # ════════════════════════════════════════════════════════════
    # GRAPH 2 — Anomaly Nodes Subgraph (GNNExplainer output)
    # ════════════════════════════════════════════════════════════
    try:
        import networkx as nx
        from matplotlib.colors import Normalize
        from matplotlib.cm import ScalarMappable

        if explanations and node_scores_dict:
            # Use SL-GAD node scores; fall back to first available
            ns_key   = "SL-GAD" if "SL-GAD" in node_scores_dict else list(node_scores_dict.keys())[0]
            ns       = node_scores_dict[ns_key]          # [51] node scores

            # Pick the explanation with the highest Fidelity+
            best_expl = max(explanations,
                key=lambda e: e["faithfulness"]["fidelity_plus"])
            node_subset = best_expl["node_subset"]       # original sensor indices
            edge_mask   = best_expl["edge_mask"]
            binary_mask = best_expl["binary_mask"]
            orig_score  = best_expl["orig_score"]
            target_idx  = int(np.array(node_subset)[
                np.array([ns[i] for i in node_subset]).argmax()
            ])

            # Build subgraph on original sensor indices
            Gs = nx.DiGraph()
            Gs.add_nodes_from(node_subset)

            # Re-map subgraph edges back to original indices
            sub_ei  = best_expl["subgraph"].edge_index
            sel_imp = edge_mask[binary_mask.bool()].tolist()
            src_l   = sub_ei[0].tolist()
            dst_l   = sub_ei[1].tolist()
            edge_imps = {}
            for j, (s, d) in enumerate(zip(src_l, dst_l)):
                if s < len(node_subset) and d < len(node_subset):
                    orig_s = int(node_subset[s])
                    orig_d = int(node_subset[d])
                    imp = float(sel_imp[j % len(sel_imp)]) if sel_imp else 0.1
                    Gs.add_edge(orig_s, orig_d, weight=imp)
                    edge_imps[(orig_s, orig_d)] = imp

            # Layout
            try:
                pos_s = nx.spring_layout(Gs, seed=42, k=1.8, weight="weight")
            except Exception:
                pos_s = nx.circular_layout(Gs)

            # Colour nodes by anomaly score (red = high)
            cmap_s  = plt.cm.RdYlGn_r
            norm_s  = Normalize(vmin=0, vmax=1)
            n_colors = [cmap_s(norm_s(float(ns[n]) if n < len(ns) else 0.0))
                        for n in Gs.nodes()]

            # Edge thickness by importance
            edge_list   = list(Gs.edges())
            edge_widths = [edge_imps.get(e, 0.1) * 5 + 0.3 for e in edge_list]

            fig, ax = plt.subplots(figsize=(12, 8))
            fig.patch.set_facecolor("white")
            ax.set_facecolor("#F8F8F8")

            # Stage background bands
            STAGE_RANGES = [(0,5),(5,16),(16,25),(25,34),(34,48),(48,51)]
            STAGE_FILLS  = ["#EBF4FC","#E8F5EF","#FDF3E4","#FCE8E8","#F3EDF9","#E8F3F9"]
            for (s, e), fc in zip(STAGE_RANGES, STAGE_FILLS):
                stage_in_sub = [n for n in Gs.nodes() if s <= n < e]
                if stage_in_sub:
                    xs = [pos_s[n][0] for n in stage_in_sub]
                    ys = [pos_s[n][1] for n in stage_in_sub]
                    import matplotlib.patches as mp
                    rect = mp.FancyBboxPatch(
                      (min(xs)-0.12, min(ys)-0.12),
                      max(xs) - min(xs) + 0.24,
                      max(ys) - min(ys) + 0.24,
                      boxstyle="round,pad=0.05",
                      linewidth=0.5, edgecolor="#cccccc",
                      facecolor=fc, alpha=0.25, zorder=0,
                    )
                    ax.add_patch(rect)

            # Draw edges
            nx.draw_networkx_edges(
                Gs, pos_s, ax=ax, edgelist=edge_list,
                width=edge_widths, alpha=0.65,
                edge_color="#D85A30", arrows=True, arrowsize=12,
                connectionstyle="arc3,rad=0.12",
            )

            # Draw nodes — normal size
            normal_nodes  = [n for n in Gs.nodes() if n != target_idx]
            target_nodes  = [target_idx]

            if normal_nodes:
                nc_normal = [cmap_s(norm_s(float(ns[n]) if n < len(ns) else 0.0))
                             for n in normal_nodes]
                nx.draw_networkx_nodes(
                    Gs, pos_s, ax=ax, nodelist=normal_nodes,
                    node_color=nc_normal, node_size=500,
                    edgecolors="#555", linewidths=0.8,
                )

            # Target node — larger star marker
            nx.draw_networkx_nodes(
                Gs, pos_s, ax=ax, nodelist=target_nodes,
                node_color=["#e63946"], node_size=900,
                node_shape="*", edgecolors="#7f0000", linewidths=2.0,
            )

            # Labels: show sensor name for top-5 anomalous + target
            top5_in_sub = sorted(
                Gs.nodes(),
                key=lambda n: float(ns[n]) if n < len(ns) else 0.0,
                reverse=True
            )[:5]
            labels_nx = {n: SWAT_SENSOR_NAMES[n] for n in top5_in_sub}
            nx.draw_networkx_labels(
                Gs, pos_s, labels=labels_nx, ax=ax,
                font_size=8, font_weight="bold", font_color="#3D0000",
            )

            # Colorbar for anomaly score
            sm = ScalarMappable(cmap=cmap_s, norm=norm_s)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
            cbar.set_label("Anomaly score  (red = high)", fontsize=9)

            # Annotation box for target sensor
            tgt_name  = SWAT_SENSOR_NAMES[target_idx]
            tgt_score = float(ns[target_idx]) if target_idx < len(ns) else 0.0
            fid_plus  = best_expl["faithfulness"]["fidelity_plus"]
            ax.annotate(
                f"★ {tgt_name}\nscore = {tgt_score:.4f}\nFidelity⁺ = {fid_plus:.3f}",
                xy=pos_s[target_idx],
                xytext=(pos_s[target_idx][0] + 0.25,
                        pos_s[target_idx][1] + 0.25),
                fontsize=9, fontweight="bold", color="#7f0000",
                bbox=dict(boxstyle="round,pad=0.4", fc="#FFF0F0",
                          ec="#e63946", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="#e63946", lw=1.5),
            )

            ax.set_title(
                f"StructXAI — GNNExplainer Anomaly Subgraph  |  SWaT\n"
                f"Target sensor: {SWAT_SENSOR_NAMES[target_idx]}  "
                f"(score={tgt_score:.4f})  |  "
                f"{len(Gs.nodes())} nodes, {len(edge_list)} edges  |  "
                f"Edge thickness = GNNExplainer importance weight\n"
                f"★ = most anomalous sensor  |  Red nodes = high anomaly score",
                fontsize=10, fontweight="bold", pad=12,
            )
            ax.axis("off")
            plt.tight_layout()
            p2 = os.path.join(out_dir, "GRAPH2_anomaly_subgraph.png")
            plt.savefig(p2, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"  [GRAPH 2]  Anomaly nodes subgraph → {p2}")

        else:
            print("  [GRAPH 2]  Skipped — no explanations available yet.")

    except ImportError:
        print("  [GRAPH 2]  Skipped — networkx not installed.")

    # ════════════════════════════════════════════════════════════
    # ORIGINAL PLOTS (unchanged)
    # ════════════════════════════════════════════════════════════

    # 1. ROC + PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("StructXAI — SWaT | Anomaly Detection", fontsize=13, fontweight="bold")
    for (name, scores), col in zip(score_dict.items(), colors):
        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
        axes[0].plot(fpr, tpr, lw=2, color=col, label=f"{name} (AUC={auc:.4f})")
        pr, rc, _  = precision_recall_curve(labels, scores)
        ap = average_precision_score(labels, scores)
        axes[1].plot(rc, pr, lw=2, color=col, label=f"{name} (AP={ap:.4f})")
    for ax, (xl, yl, tl) in zip(axes, [
        ("FPR", "TPR", "ROC Curve — SWaT"),
        ("Recall", "Precision", "PR Curve — SWaT"),
    ]):
        ax.plot([0,1],[0,1],"k--",lw=1,alpha=.4)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(tl)
        ax.legend(fontsize=9); ax.grid(alpha=.3)
        ax.set_xlim([0,1]); ax.set_ylim([0,1.01])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_pr_swat.png"), dpi=150, bbox_inches="tight")
    plt.close(); print(f"  [Plot]  ROC/PR → {out_dir}/roc_pr_swat.png")

    # 2. Score distribution over time
    fig, axes = plt.subplots(len(score_dict), 1, figsize=(14, 4 * len(score_dict)))
    if len(score_dict) == 1: axes = [axes]
    for ax, (name, scores), col in zip(axes, score_dict.items(), colors):
        t = np.arange(len(scores))
        _mark_attacks(ax, labels)
        ax.plot(t, scores, lw=0.8, color=col, alpha=0.85, label=f"{name} score")
        ax.set_xlabel("Timestep"); ax.set_ylabel("Anomaly score")
        ax.set_title(f"{name} — SWaT time-series anomaly scores  (red = attack window)")
        ax.legend(fontsize=9); ax.grid(alpha=.2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "timeseries_scores_swat.png"), dpi=150, bbox_inches="tight")
    plt.close(); print(f"  [Plot]  Time-series → {out_dir}/timeseries_scores_swat.png")

    # 3. Training loss
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, lv), col in zip(losses_dict.items(), colors):
        ax.plot(lv, lw=2, color=col, label=name)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Training Loss — SWaT", fontsize=11)
    ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_loss_swat.png"), dpi=150, bbox_inches="tight")
    plt.close(); print(f"  [Plot]  Loss → {out_dir}/training_loss_swat.png")

    # 4. Faithfulness bars
    if faith_dict:
        fig, ax = plt.subplots(figsize=(8, 4))
        metrics = ["Fidelity+_mean", "Fidelity-_mean", "Sparsity_mean"]
        x = np.arange(len(metrics))
        for i, (name, fs) in enumerate(faith_dict.items()):
            vals = [fs[m] for m in metrics]
            errs = [fs[m.replace("mean", "std")] for m in metrics]
            ax.bar(x + i*0.3, vals, 0.3, yerr=errs,
                   label=name, color=colors[i % len(colors)], alpha=.85, capsize=4)
        ax.set_xticks(x+0.15)
        ax.set_xticklabels([m.replace("_mean","") for m in metrics])
        ax.set_ylim(top=1.0); ax.axhline(0, color="k", lw=.6); ax.set_title("Faithfulness — SWaT")
        ax.legend(); ax.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "faithfulness_swat.png"), dpi=150, bbox_inches="tight")
        plt.close(); print(f"  [Plot]  Faithfulness → {out_dir}/faithfulness_swat.png")

    # 5. SWaT sensor graph anomaly heatmap
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_title("SWaT Sensor Anomaly Scores (SL-GAD)", fontsize=11)
    if "SL-GAD" in score_dict:
        ts = score_dict["SL-GAD"]
        _mark_attacks(ax, labels)
        ax.plot(ts, lw=1, color="#e63946", alpha=0.8, label="SL-GAD score")
        ax.legend(fontsize=9)
    ax.set_xlabel("Timestep"); ax.set_ylabel("Anomaly score")
    ax.grid(alpha=.2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sensor_heatmap_swat.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot]  Sensor heatmap → {out_dir}/sensor_heatmap_swat.png")
# ── Ablation PR curves (one per variant) ─────────────────────
    # Generates a dedicated PR curve figure for the ablation study.
    # All four variants share the same detection scores (same model
    # and threshold), so the curve is identical across A–D.
    # This figure shows the full Precision-Recall trade-off across
    # ALL thresholds, not just the fixed operating point reported in
    # the table — directly addressing the reviewer's request.
    if "SL-GAD" in score_dict:
        fig, ax = plt.subplots(figsize=(8, 6))
        scores_pr = score_dict["SL-GAD"]
        pr_vals, rc_vals, thresholds = precision_recall_curve(labels, scores_pr)
        ap_val = average_precision_score(labels, scores_pr)

        # Full PR curve
        ax.plot(rc_vals, pr_vals, lw=2.5, color="#e63946",
                label=f"SL-GAD  (AP = {ap_val:.4f})")

        # Mark the fixed operating point used in the table
        from sklearn.metrics import roc_curve as _roc
        fpr_v, tpr_v, thr_v = _roc(labels, scores_pr)
        j_idx   = int(np.argmax(tpr_v - fpr_v))
        opt_thr = float(thr_v[j_idx])

        # Find closest point on PR curve to the operating threshold
        thr_diffs = np.abs(thresholds - opt_thr)
        op_idx    = int(np.argmin(thr_diffs))
        op_pre    = float(pr_vals[op_idx])
        op_rec    = float(rc_vals[op_idx])

        ax.scatter([op_rec], [op_pre], color="#e63946", s=120,
                   zorder=5, marker="D",
                   label=f"Operating point  (Pre={op_pre:.3f}, Rec={op_rec:.3f})")
        ax.annotate(
            f"  thr = {opt_thr:.3f}",
            xy=(op_rec, op_pre),
            xytext=(op_rec + 0.04, op_pre - 0.06),
            fontsize=9, color="#7f0000",
            arrowprops=dict(arrowstyle="->", color="#7f0000", lw=1.2),
        )

        # No-skill baseline (random classifier)
        baseline = float(labels.sum()) / len(labels)
        ax.axhline(baseline, color="gray", lw=1.2, ls="--",
                   label=f"No-skill baseline  (P = {baseline:.3f})")

        ax.set_xlabel("Recall",    fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title(
            "Precision-Recall Curve — SWaT\n"
            "(All ablation variants A–D share this curve;\n"
            " diamond = fixed operating point used in ablation table)",
            fontsize=11, fontweight="bold",
        )
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
        ax.legend(fontsize=10, loc="upper right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        pr_path = os.path.join(out_dir, "ablation_pr_curve_swat.png")
        plt.savefig(pr_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Plot]  Ablation PR curve → {pr_path}")

# ══════════════════════════════════════════════════════════════════
# ABLATION STUDY
# ══════════════════════════════════════════════════════════════════
