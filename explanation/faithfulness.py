"""Faithfulness summaries and intervention analysis (paper Eq. 6)."""
import numpy as np
import torch
from explanation.gnn_explainer import faithfulness_for_mask


def compute_faithfulness_summary(explanations):
    def col(k): return [e["faithfulness"][k] for e in explanations]
    def stat(v): return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4))
    fp, fm, sp = col("fidelity_plus"), col("fidelity_minus"), col("sparsity")
    rnd = [v for v in col("fidelity_plus_random") if v is not None]
    s = {"Fidelity+_mean": stat(fp)[0], "Fidelity+_std": stat(fp)[1],
         "Fidelity-_mean": stat(fm)[0], "Fidelity-_std": stat(fm)[1],
         "Sparsity_mean": stat(sp)[0], "Sparsity_std": stat(sp)[1],
         "Fidelity+_random_baseline_mean": stat(rnd)[0] if rnd else None,
         "n_explanations": len(explanations),
         "per_explanation_fidelity_plus": fp}
    print("\n  ┌─ GNNExplainer Faithfulness (Fid+ = relative score drop when S is removed) ──")
    for k, v in s.items():
        if k != "per_explanation_fidelity_plus" and v is not None:
            print(f"  │  {k:<34} {v}")
    print(f"  └{'─'*64}")
    return s


def _faithfulness_for_edge_mask(model, data, node_idx, edge_mask, cand_mask=None, device="cpu"):
    return faithfulness_for_mask(model, data, node_idx, edge_mask, cand_mask=cand_mask, device=device)


def _mean_faithfulness(records):
    if not records:
        return {"Fid+": None, "Fid-": None, "Sparsity": None, "n_explanations": 0}
    return {"Fid+": round(float(np.mean([r["fidelity_plus"] for r in records])), 4),
            "Fid-": round(float(np.mean([r["fidelity_minus"] for r in records])), 4),
            "Sparsity": round(float(np.mean([r["sparsity"] for r in records])), 4),
            "n_explanations": len(records)}


@torch.no_grad()
def intervention_analysis(model, datas, explanations, node_indices, device, fractions=(0.1, 0.2, 0.3)):
    """Delete the top-ranked explanation edges vs. the same number of random candidate edges."""
    rng = np.random.default_rng(2026); rows = []
    for frac in fractions:
        ranked_d, random_d = [], []
        for data, expl, nidx in zip(datas, explanations, node_indices):
            x, ei = data.x.to(device), data.edge_index.to(device)
            s0 = float(model.raw_score(x, ei)[nidx]); den = abs(s0) + 1e-8
            cand = np.where(expl["cand_mask"].numpy())[0]
            k = max(1, int(round(len(cand) * frac)))
            order = cand[np.argsort(-expl["edge_mask"].numpy()[cand])]
            for pick, bucket in ((order[:k], ranked_d), (rng.choice(cand, size=k, replace=False), random_d)):
                keep = torch.ones(ei.shape[1], dtype=torch.bool, device=device)
                keep[torch.as_tensor(pick, device=device)] = False
                bucket.append((s0 - float(model.raw_score(x, ei[:, keep])[nidx])) / den)
        rows.append({"masked_fraction_of_candidate_edges": frac,
                     "topk_relative_score_drop": round(float(np.mean(ranked_d)), 4),
                     "random_relative_score_drop": round(float(np.mean(random_d)), 4),
                     "n_explanations": len(explanations)})
    print("  [Intervention] delete top-ranked vs random candidate edges (relative score drop)")
    for r in rows:
        print(f"    {r['masked_fraction_of_candidate_edges']:.0%}: top-k={r['topk_relative_score_drop']:.4f}  "
              f"random={r['random_relative_score_drop']:.4f}")
    return rows
