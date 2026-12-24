"""Ablation study (paper Sec. IV-B).  All variants use the SAME detector, the SAME alerts / target nodes
and the SAME Gemini model; only the explanation pathway changes.

  U  Unconstrained LLM        : LLM sees only the central sensor name + score (no subgraph, no verification)
  B  StructXAI w/o verification: GNNExplainer subgraph + constrained prompt, RAW first answer
  A  Full StructXAI           : B + claim verification / repair loop  (same first answer as B)
  C  Raw 2-hop graph -> LLM   : 2-hop neighbourhood (edges ranked by |r|) instead of GNNExplainer, + verification
  D  Random subgraph -> LLM   : random k candidate edges instead of GNNExplainer, + verification

Hallucination is always measured claim-level against the evidence subgraph S_i that was given to
(or, for U, would have been given to) the LLM:  Halluc = N_unsup / N_total  (Eq. 7).
"""
import os
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph

from config import SWAT_SENSOR_NAMES, DEFAULT_LLM_PROVIDER, DEFAULT_GT_Z_THRESH
from detection.anomaly_scoring import get_ground_truth_anomaly_sensors
from explanation.payload_builder import build_llm_payload_v2_swat
from explanation.faithfulness import _mean_faithfulness
from explanation.gnn_explainer import faithfulness_for_mask
from llm.llm_client import explain_top_anomalies
from llm.hallucination import compute_hallucination_rate, compute_hallucination_rate_vs_ground_truth


def _expl_from_mask(data, node_idx, mask_bool, importance, faith):
    ei = data.edge_index.cpu(); mask_bool = mask_bool.cpu()
    sel = ei[:, mask_bool]
    ns = torch.unique(torch.cat([sel.flatten(), torch.tensor([int(node_idx)])]))
    o2n = {int(v): i for i, v in enumerate(ns)}
    sub = Data(x=data.x[ns], num_nodes=len(ns),
               edge_index=torch.stack([torch.tensor([o2n[int(v)] for v in sel[0]], dtype=torch.long),
                                       torch.tensor([o2n[int(v)] for v in sel[1]], dtype=torch.long)]))
    return {"subgraph": sub, "node_subset": ns.numpy(), "edge_mask": importance.float().cpu(),
            "binary_mask": mask_bool.float(), "faithfulness": faith, "node_idx": int(node_idx)}


def _row(label, desc, results, faith_records, n_edges, src):
    raw = compute_hallucination_rate(results, stage="raw", include_sources=src) if results else None
    fin = compute_hallucination_rate(results, stage="final", include_sources=src) if results else None
    row = {"variant": label, "description": desc,
           "hallucination_rate_raw": raw["hallucination_rate"] if raw else None,
           "hallucination_rate_final": fin["hallucination_rate"] if fin else None,
           "sensor_ref_rate_macro_raw": raw.get("macro_sensor_reference_rate") if raw else None,
           "sensor_ref_rate_macro_final": fin.get("macro_sensor_reference_rate") if fin else None,
           "n_claims": raw["n_total_claims"] if raw and raw["n_evaluated"] else 0,
           "n_unsupported_raw": raw["n_unsupported_claims"] if raw and raw["n_evaluated"] else None,
           "n_unsupported_final": fin["n_unsupported_claims"] if fin and fin["n_evaluated"] else None,
           "n_explanations": raw["n_evaluated"] if raw else 0,
           "subgraph_edges_mean": round(float(np.mean(n_edges)), 2) if n_edges else None,
           "mean_inference_ms": round(float(np.mean([r["inference_ms"] for r in results])), 1) if results else None}
    row.update(_mean_faithfulness(faith_records) if faith_records else
               {"Fid+": None, "Fid-": None, "Sparsity": None, "n_explanations": 0})
    return row


def run_ablation(model, alerts, explanations, payloads, device="cpu", api_key=None, gemini_model=None,
                 provider=None, swat_data=None, top_edges=15, gt_z_thresh=None,
                 max_repairs=1, num_hops=2):
    provider = provider or DEFAULT_LLM_PROVIDER
    model = model.to(device).eval()
    has_key = provider == "mock" or bool(api_key or os.environ.get("GEMINI_API_KEY", "")
                                         or os.environ.get("GOOGLE_API_KEY", ""))
    src = ("api", "mock") if provider == "mock" else ("api",)
    print("\n[Ablation] U / B / A / C / D on the same alerts "
          f"(provider={provider}, live={'yes' if has_key else 'NO KEY -> hallucination N/R'})")

    # ---- C and D explanation objects (computed even without a key: Fid+ needs no LLM) ----
    c_expl, d_expl, c_f, d_f, c_edges, d_edges = [], [], [], [], [], []
    rng = np.random.default_rng(42)
    for al, ex in zip(alerts, explanations):
        data, n = al["data"], int(al["node_idx"])
        ei = data.edge_index
        _, _, _, cand = k_hop_subgraph(n, num_hops, ei, num_nodes=data.x.shape[0])
        fc = faithfulness_for_mask(model, data, n, cand, cand_mask=cand, device=device)
        w = data.edge_weight.float() if getattr(data, "edge_weight", None) is not None else torch.ones(ei.shape[1])
        imp_c = torch.where(cand, w, torch.zeros_like(w))
        c_expl.append(_expl_from_mask(data, n, cand, imp_c, fc)); c_f.append(fc); c_edges.append(int(cand.sum()))
        k = int(ex["binary_mask"].bool().sum()); pool = np.where(cand.numpy())[0]
        pick = rng.choice(pool, size=min(k, len(pool)), replace=False)
        rm = torch.zeros(ei.shape[1], dtype=torch.bool); rm[torch.as_tensor(pick)] = True
        fd = faithfulness_for_mask(model, data, n, rm, cand_mask=cand, device=device)
        d_expl.append(_expl_from_mask(data, n, rm, rm.float(), fd)); d_f.append(fd); d_edges.append(int(rm.sum()))

    def mk_payloads(expls):
        return [build_llm_payload_v2_swat(e, al["node_z"], al["node_idx"], SWAT_SENSOR_NAMES,
                                          top_edges=top_edges, sensor_states=al.get("sensor_states"))
                for e, al in zip(expls, alerts)]
    p_c, p_d = mk_payloads(c_expl), mk_payloads(d_expl)
    a_f = [e["faithfulness"] for e in explanations]
    a_edges = [e["faithfulness"]["selected_edges"] for e in explanations]

    res_u = res_a = res_c = res_d = None
    if has_key:
        kw = dict(api_key=api_key, model=gemini_model, provider=provider, max_repairs=max_repairs)
        n = len(payloads)
        print("  U — Unconstrained LLM");  res_u = explain_top_anomalies(explanations, payloads, n_top=n, mode="unconstrained", verify=False, **kw)
        print("  A/B — Full StructXAI / no verification"); res_a = explain_top_anomalies(explanations, payloads, n_top=n, mode="grounded", verify=True, **kw)
        print("  C — Raw 2-hop graph");    res_c = explain_top_anomalies(c_expl, p_c, n_top=n, mode="grounded", verify=True, **kw)
        print("  D — Random subgraph");    res_d = explain_top_anomalies(d_expl, p_d, n_top=n, mode="grounded", verify=True, **kw)

    rows = []
    rows.append(_row("U", "Unconstrained LLM (no subgraph, no verification)", res_u, [], [], src))
    rows[-1]["hallucination_rate"] = rows[-1]["hallucination_rate_raw"]
    rb = _row("B", "StructXAI without verification (raw constrained answer)", res_a, a_f, a_edges, src)
    rb["hallucination_rate"] = rb["hallucination_rate_raw"]; rows.append(rb)
    ra = _row("A", "Full StructXAI (constrained prompt + verification/repair)", res_a, a_f, a_edges, src)
    ra["hallucination_rate"] = ra["hallucination_rate_final"]; rows.append(ra)
    rc = _row("C", "Raw 2-hop graph -> LLM (+verification)", res_c, c_f, c_edges, src)
    rc["hallucination_rate"] = rc["hallucination_rate_final"]; rows.append(rc)
    rd = _row("D", "Random subgraph -> LLM (+verification)", res_d, d_f, d_edges, src)
    rd["hallucination_rate"] = rd["hallucination_rate_final"]; rows.append(rd)

    # secondary metric: cited sensors vs data-derived ground-truth anomalous sensors
    if has_key and swat_data is not None:
        gt = get_ground_truth_anomaly_sensors(swat_data, z_thresh=gt_z_thresh or DEFAULT_GT_Z_THRESH)
        for r, res, stage in ((rows[0], res_u, "raw"), (rows[1], res_a, "raw"), (rows[2], res_a, "final"),
                              (rows[3], res_c, "final"), (rows[4], res_d, "final")):
            r["hallucination_rate_vs_ground_truth"] = compute_hallucination_rate_vs_ground_truth(
                res, gt, SWAT_SENSOR_NAMES, stage=stage, include_sources=src)["hallucination_rate"]

    # reduction summary (red text in Abstract: exact reduction vs. unconstrained baseline)
    byl = {r["variant"]: r for r in rows}
    summary = {"reportable": bool(has_key and provider != "mock")}
    U, B, A = (byl[k]["hallucination_rate"] for k in ("U", "B", "A"))
    def red(base, new):
        if base is None or new is None or base == 0: return None
        return {"absolute": round(base - new, 4), "relative_pct": round(100 * (base - new) / base, 2)}
    mU, mB, mA = (byl[k]["sensor_ref_rate_macro_raw"] if k in ("U", "B") else byl[k]["sensor_ref_rate_macro_final"] for k in ("U", "B", "A"))
    summary["sensor_ref_macro"] = {"U": mU, "B": mB, "A": mA, "A_vs_U": red(mU, mA)}
    summary["A_vs_U"] = red(U, A); summary["B_vs_U"] = red(U, B); summary["A_vs_B"] = red(B, A)

    print("\n" + "=" * 128); print("Ablation Study — SWaT (same alerts, same detector, same Gemini model)"); print("=" * 128)
    print(f"{'Var':<4}{'Description':<58}{'Fid+':>8}{'Fid-':>8}{'Spars':>8}{'Edges':>7}{'Claims':>8}{'Halluc':>9}")
    print("-" * 128)
    f = lambda v, d=4: "  N/A" if v is None else f"{v:.{d}f}"
    for r in rows:
        print(f"{r['variant']:<4}{r['description']:<58}{f(r.get('Fid+')):>8}{f(r.get('Fid-')):>8}"
              f"{f(r.get('Sparsity')):>8}{f(r.get('subgraph_edges_mean'),1):>7}{r['n_claims']:>8}"
              f"{('N/R' if r['hallucination_rate'] is None else format(r['hallucination_rate'], '.4f')):>9}")
    print("=" * 128)
    if summary["A_vs_U"]:
        print(f"  Reduction A vs U: {summary['A_vs_U']}   B vs U: {summary['B_vs_U']}   A vs B: {summary['A_vs_B']}")
    if provider == "mock":
        print("  *** MOCK LLM: numbers above only test the plumbing and MUST NOT be reported. ***")
    return {"rows": rows, "reduction": summary, "provider": provider, "model": gemini_model,
            "payload_variants": {"A": res_a and [{k: r[k] for k in ("sensor_name", "explanation_raw", "explanation", "verification_raw", "verification")} for r in res_a]}}
