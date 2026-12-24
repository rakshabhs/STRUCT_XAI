"""StructXAI orchestration entry point (paper pipeline, Gemini backend).

Pipeline:  SWaT -> window snapshots G_t -> GNN detector (DOMINANT / SL-GAD) -> alerts
        -> GNNExplainer subgraph S_i -> JSON evidence -> constrained Gemini prompt
        -> claim verification (+repair) -> metrics / ablation / dashboard files.
"""
import os, sys, json, argparse, time, warnings, platform, importlib.metadata as md
import numpy as np
import torch
warnings.filterwarnings("ignore")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
from config import *
from utils.reproducibility import _safe_load, set_seed
from torch_geometric.data import Data
from data.data_loader import load_swat
from graph.graph_builder import build_temporal_graph_swat, apply_pca, make_snapshots
from detection.models import DOMINANT, SLGAD
from detection.training import train_model_v2, train_on_snapshots
from detection.anomaly_scoring import make_node_scores_from_timeseries, threshold_from_train_scores
from detection.gnn_scoring import gnn_detection_scores
from detection.metrics import (compute_detection_metrics, compute_etaf1, event_coverage,
                               threshold_sensitivity)
from explanation.gnn_explainer import StructXAIExplainerV2
from explanation.faithfulness import compute_faithfulness_summary, intervention_analysis
from explanation.payload_builder import build_llm_payload_v2_swat
from llm.llm_client import explain_top_anomalies, configure_runtime, LLM_RUNTIME
from llm.hallucination import repeated_grounding_evaluation, compute_hallucination_rate
from evaluation.results import print_comparison_table
from evaluation.visualization import save_all_plots
from ablation.ablation_study import run_ablation


def _pyver(name):
    try: return md.version(name)
    except Exception: return None


def _py(o):
    """json default: numpy / torch -> python"""
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, torch.Tensor): return o.tolist()
    return str(o)


def select_alerts(win_scores, ends, n, min_gap):
    chosen = []
    for k in np.argsort(win_scores)[::-1]:
        if all(abs(int(ends[k]) - int(ends[c])) >= min_gap for c in chosen):
            chosen.append(int(k))
        if len(chosen) == n: break
    return chosen


def sensor_states_for(swat_data, end, window):
    X, Xtr = swat_data["X_test"], swat_data["X_train"]
    seg = X[max(0, end - window + 1): end + 1]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    mean, last = seg.mean(0), seg[-1]
    return {i: {"window_mean": round(float(mean[i]), 4), "window_last": round(float(last[i]), 4),
                "z_vs_normal": round(float((mean[i] - mu[i]) / sd[i]), 2)} for i in range(len(mean))}


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    set_seed(args.seed)
    t_run0 = time.time()
    hardware = {"platform": platform.platform(), "python": sys.version.split()[0], "device": str(device),
                "cpu_count": os.cpu_count(), "gpu_used": False,
                "packages": {p: _pyver(p) for p in ("torch", "torch_geometric", "numpy", "pandas",
                                                    "scikit-learn", "google-genai", "networkx", "streamlit", "plotly")}}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        hardware["gpu"] = torch.cuda.get_device_name(device); hardware["gpu_used"] = True

    if args.fast:
        args.epochs, args.n_explain = 30, 2; n_train_synth, n_test_synth = 5000, 2000
    else:
        n_train_synth, n_test_synth = 50000, 20000

    models_list = [m.strip() for m in (args.gemini_models or args.gemini_model or DEFAULT_GEMINI_MODEL).split(",") if m.strip()]
    provider = args.llm_provider
    key_present = bool(args.api_key or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", ""))
    live_llm = (provider == "mock") or key_present
    llm_src = ("api", "mock") if provider == "mock" else ("api",)
    configure_runtime(fallback_models=[m.strip() for m in (args.fallback_models or "").split(",") if m.strip()],
                      thinking_level=args.thinking_level, cache_dir=None if args.no_cache else os.path.join(args.out_dir, "llm_cache"),
                      max_retries=args.llm_retries)

    print("=" * 74); print("  StructXAI — SWaT  (GNN snapshots -> GNNExplainer -> Gemini -> verification)")
    print("=" * 74)
    print(f"  scoring={args.scoring}  window={args.window} stride={args.stride}  corr_tau={args.corr_threshold}  "
          f"LLM provider={provider}  models={models_list}  live_llm={live_llm}")

    # ── STEP 1 data ─────────────────────────────────────────────────
    print("\n[Step 1]  Loading SWaT ...")
    swat_data = load_swat(swat_csv=args.swat_csv, normal_csv=args.normal_csv,
                          n_train_synth=n_train_synth, n_test_synth=n_test_synth)
    labels = swat_data["y_test"]
    data_source = "real" if (args.swat_csv and os.path.exists(args.swat_csv)) else "synthetic"
    T_tr, T_te = len(swat_data["X_train"]), len(swat_data["X_test"])

    # ── STEP 2 graph ────────────────────────────────────────────────
    print("\n[Step 2]  Building sensor graph (physical edges + |r|>tau edges) ...")
    graph_data = build_temporal_graph_swat(swat_data, window=args.window, stride=args.stride,
                                           corr_threshold=args.corr_threshold)
    graph_data, in_dim = apply_pca(graph_data, n_components=9)
    ei = graph_data.edge_index.to(device)

    # ── STEP 3 train + score ────────────────────────────────────────
    dominant = DOMINANT(in_dim=in_dim, hidden_dim=128, embed_dim=32, alpha=0.5)
    slgad = SLGAD(in_dim=in_dim, hidden_dim=128, embed_dim=32, n_heads=4, mask_rate=0.20, beta=0.40)
    lr_dom, lr_slg = 1e-3, 5e-4
    ts = {}
    if args.scoring == "gnn":
        print("\n[Step 3]  Snapshot training on NORMAL windows ...")
        X_tr, tr_ends = make_snapshots(swat_data, graph_data, "train")
        X_te, te_ends = make_snapshots(swat_data, graph_data, "test")
        print(f"          train windows={len(X_tr):,}  test windows={len(X_te):,}")
        tk = dict(n_epochs=args.epochs, batch_size=args.batch_snapshots, steps_per_epoch=args.steps_per_epoch,
                  warmup_ratio=0.10, patience=50, device=device, log_every=max(1, args.epochs // 5))
        t0 = time.time(); losses_dom = train_on_snapshots(dominant, X_tr, graph_data.edge_index, lr=lr_dom, **tk)
        train_dom_s = time.time() - t0
        t0 = time.time(); losses_slgad = train_on_snapshots(slgad, X_tr, graph_data.edge_index, lr=lr_slg, **tk)
        train_slgad_s = time.time() - t0
        print(f"          trained: DOMINANT {train_dom_s:.1f}s, SL-GAD {train_slgad_s:.1f}s")
        print("\n[Score]   Node z-scores -> window score (top-%d mean) -> timestep scores ..." % args.node_agg_topk)
        t0 = time.time()
        sc = {}
        for nm, m in (("DOMINANT", dominant), ("SL-GAD", slgad)):
            m.eval()
            sc[nm] = gnn_detection_scores(m, graph_data, X_tr, tr_ends, X_te, te_ends, T_tr, T_te,
                                          device, args.node_agg_topk)
        scoring_s = time.time() - t0
        norm = {}
        for nm in sc:
            lo, hi = float(sc[nm]["ts_train"].min()), float(sc[nm]["ts_train"].max())
            norm[nm] = {"train": (sc[nm]["ts_train"] - lo) / (hi - lo + 1e-8),
                        "test": (sc[nm]["ts_test"] - lo) / (hi - lo + 1e-8)}
        train_dom, ts_dom = norm["DOMINANT"]["train"].astype(np.float32), norm["DOMINANT"]["test"].astype(np.float32)
        train_slgad, ts_slgad = norm["SL-GAD"]["train"].astype(np.float32), norm["SL-GAD"]["test"].astype(np.float32)
    else:
        print("\n[Step 3]  LEGACY statistical-fusion scoring (GNN weight = 10%; NOT the paper's detector) ...")
        x = graph_data.x.to(device)
        t0 = time.time(); losses_dom = train_model_v2(dominant, graph_data, n_epochs=args.epochs, lr=lr_dom, warmup_ratio=0.10,
                                                       patience=50, device=device, log_every=max(1, args.epochs // 5)); train_dom_s = time.time() - t0
        t0 = time.time(); losses_slgad = train_model_v2(slgad, graph_data, n_epochs=args.epochs, lr=lr_slg, warmup_ratio=0.10,
                                                         patience=50, device=device, log_every=max(1, args.epochs // 5)); train_slgad_s = time.time() - t0
        dominant.eval(); slgad.eval()
        def _norm(m):
            tr = make_node_scores_from_timeseries(m, swat_data, graph_data, device, split="train", normalize=False)
            lo, hi = float(tr.min()), float(tr.max())
            return (((tr - lo) / (hi - lo + 1e-8)).astype(np.float32),
                    make_node_scores_from_timeseries(m, swat_data, graph_data, device, score_min=lo, score_max=hi))
        train_dom, ts_dom = _norm(dominant); train_slgad, ts_slgad = _norm(slgad); scoring_s = 0.0
        sc = None

    thr_dom = threshold_from_train_scores(train_dom, args.threshold_quantile)
    thr_slgad = threshold_from_train_scores(train_slgad, args.threshold_quantile)
    print(f"  [Threshold] q={args.threshold_quantile}: DOMINANT={thr_dom:.4f}  SL-GAD={thr_slgad:.4f} (from NORMAL train scores)")

    # ── STEP 6a/b detection metrics ─────────────────────────────────
    print("\n[Step 6a] Detection metrics ...")
    met_dom = compute_detection_metrics(ts_dom, labels, "DOMINANT (ours)", threshold=thr_dom, point_adjust=args.point_adjust)
    met_slgad = compute_detection_metrics(ts_slgad, labels, "SL-GAD (ours)", threshold=thr_slgad, point_adjust=args.point_adjust)
    print("\n[Step 6b] Event-level metrics (overlap-based; NOT official eTaPR) ...")
    eta_dom = compute_etaf1(labels, ts_dom, threshold=thr_dom)
    eta_slgad = compute_etaf1(labels, ts_slgad, threshold=thr_slgad)
    met_dom["eTaF1_val"], met_slgad["eTaF1_val"] = eta_dom, eta_slgad
    coverage = event_coverage(labels, ts_slgad, thr_slgad)
    sens = threshold_sensitivity(ts_slgad, labels, train_slgad)
    print(f"  [Coverage] per-event mean={coverage.get('mean_coverage')} median={coverage.get('median_coverage')}  "
          f"events detected(any overlap)={coverage.get('events_detected_any_overlap')}/{coverage.get('n_events')}")
    print("  [Threshold sensitivity, SL-GAD, thresholds from TRAIN only]")
    for r in sens:
        print(f"    q={r['train_quantile']:<7} thr={r['threshold']:<7} Pre={r['Pre']:<6} Rec={r['Rec']:<6} F1={r['F1']:<6} EventF1={r['EventF1_overlap']}")
    np.savez(os.path.join(args.out_dir, "predictions_swat.npz"), labels=labels, scores=ts_slgad,
             threshold=thr_slgad, preds=(ts_slgad >= thr_slgad).astype(np.int8))

    # ── STEP 4 alerts + GNNExplainer ────────────────────────────────
    print(f"\n[Step 4]  Explaining top-{args.n_explain} alerts (GNNExplainer, top_k={args.top_k} edges, hops={DEFAULT_EXPLAIN_HOPS}) ...")
    alerts = []
    if args.scoring == "gnn":
        for k in select_alerts(sc["SL-GAD"]["win_test"], te_ends, args.n_explain, args.alert_min_gap):
            z = sc["SL-GAD"]["z_test"][k]; end = int(te_ends[k]); start = end - args.window + 1
            d = Data(x=X_te[k].clone(), edge_index=graph_data.edge_index, edge_weight=graph_data.edge_weight)
            alerts.append({"data": d, "node_idx": int(np.argmax(z)), "node_z": z, "window_start": start, "window_end": end,
                           "in_labeled_attack": bool(labels[start:end + 1].any()),
                           "sensor_states": sensor_states_for(swat_data, end, args.window)})
    else:
        with torch.no_grad():
            ns = slgad.anomaly_score(graph_data.x.to(device), ei).cpu().numpy()
        z = (ns - ns.mean()) / (ns.std() + 1e-8)
        for n in np.argsort(ns)[::-1][:args.n_explain]:
            alerts.append({"data": graph_data, "node_idx": int(n), "node_z": z, "window_start": None, "window_end": None,
                           "in_labeled_attack": None, "sensor_states": None})
    explainer = StructXAIExplainerV2(model=slgad, n_epochs=DEFAULT_EXPLAINER_EPOCHS if not args.fast else 30, lr=0.02,
                                     top_k_edges=args.top_k, n_restarts=3, num_hops=DEFAULT_EXPLAIN_HOPS, device=device)
    explanations, payloads, expl_ms = [], [], []
    for rank, al in enumerate(alerts):
        t0 = time.time(); nidx = al["node_idx"]
        print(f"  Alert {rank+1}: sensor {SWAT_SENSOR_NAMES[nidx]} (N{nidx}) z={al['node_z'][nidx]:.2f}  "
              f"t=[{al['window_start']},{al['window_end']}]  true_attack={al['in_labeled_attack']}")
        expl = explainer.explain_node(al["data"], nidx)
        payload = build_llm_payload_v2_swat(expl, al["node_z"], nidx, SWAT_SENSOR_NAMES, top_edges=args.top_k,
                                            sensor_states=al["sensor_states"])
        expl_ms.append((time.time() - t0) * 1000)
        explanations.append(expl); payloads.append(payload)
        f = expl["faithfulness"]
        print(f"    restart={expl['restart_id']}  Fid+={f['fidelity_plus']:.3f} (random={f['fidelity_plus_random']})  "
              f"Fid-={f['fidelity_minus']:.3f}  sparsity={f['sparsity']:.3f}  edges={f['selected_edges']}/{f['candidate_edges']}  "
              f"type_hint={payload['anomaly_type_hint']}")
    expl_time_ms = float(np.mean(expl_ms)) if expl_ms else 0.0

    print("\n[Step 6c] Faithfulness ...")
    faith = compute_faithfulness_summary(explanations)
    node_idx_list = [a["node_idx"] for a in alerts]
    datas = [a["data"] for a in alerts]
    expl_auc = explainer.compute_explanation_auc(datas, explanations, node_idx_list)
    print(f"  Explanation AUC (auxiliary, plant-stage alignment) = {expl_auc:.4f}")
    interventions = intervention_analysis(slgad, datas, explanations, node_idx_list, device)

    # ── STEP 5 LLM + verification ───────────────────────────────────
    llm_by_model, halluc_by_model, trials_by_model = {}, {}, {}
    if live_llm:
        for m in models_list:
            print(f"\n[Step 5]  LLM = {m}  (constrained prompt + verification, max_repairs={args.max_repairs}) ...")
            res = explain_top_anomalies(explanations, payloads, api_key=args.api_key, n_top=args.n_explain, model=m,
                                        provider=provider, mode="grounded", verify=not args.no_verify,
                                        max_repairs=args.max_repairs)
            llm_by_model[m] = res
            print("\n" + "=" * 74); print(f"  VERIFIED EXPLANATIONS — {m}"); print("=" * 74)
            for r in res:
                print(f"\n  {r['sensor_name']} ({r['node_idx']}) status={r['api_call_status']} {r['inference_ms']:.0f}ms")
                print("  " + "─" * 68); print("  " + str(r["explanation"])[:1500].replace("\n", "\n  "))
                for fl in (r["verification"] or {}).get("flags", []): print(f"  ⚠ {fl}")
            print(f"\n[Step 6e] Hallucination rate (Eq. 7) — {m}")
            halluc_by_model[m] = {"raw": compute_hallucination_rate(res, stage="raw", include_sources=llm_src),
                                  "final": compute_hallucination_rate(res, stage="final", include_sources=llm_src)}
            trials_by_model[m] = (repeated_grounding_evaluation(explanations, payloads, args.api_key, n_top=args.n_explain,
                                  n_trials=args.llm_trials, model=m, provider=provider, verify=not args.no_verify,
                                  max_repairs=args.max_repairs) if (halluc_by_model[m]["raw"]["reportable"] or provider == "mock") else
                                  {"reportable": False, "reason": "No live API output."})
    else:
        print("\n[Step 5]  No Gemini key (set GEMINI_API_KEY or --api_key): LLM stage SKIPPED — hallucination = N/R.")

    # ── latency / overhead ──────────────────────────────────────────
    first = models_list[0]
    llm_ms = [r["inference_ms"] for r in llm_by_model.get(first, [])]
    overhead = {"hardware": hardware, "training_seconds": {"DOMINANT": round(train_dom_s, 2), "SL-GAD": round(train_slgad_s, 2)},
                "scoring_seconds_all_windows": round(scoring_s, 2),
                "explainer_ms_per_alert_incl_payload": round(expl_time_ms, 1),
                "llm_ms_per_alert_incl_verification": round(float(np.mean(llm_ms)), 1) if llm_ms else None,
                "end_to_end_ms_per_alert": round(expl_time_ms + float(np.mean(llm_ms)), 1) if llm_ms else None,
                "n_alerts_timed": len(alerts)}
    if hardware["gpu_used"]:
        overhead["peak_gpu_memory_mib"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 2)

    halluc_first = halluc_by_model.get(first, {}).get("raw", {"hallucination_rate": None, "reportable": False})
    print_comparison_table([met_dom, met_slgad], faith=faith, expl_auc=expl_auc, halluc=halluc_first)

    # ── ablation ────────────────────────────────────────────────────
    ablation_results = None
    if args.ablation and not args.fast:
        try:
            ablation_results = run_ablation(slgad, alerts, explanations, payloads, device=device, api_key=args.api_key,
                                            gemini_model=first, provider=provider, swat_data=swat_data, top_edges=args.top_k,
                                            max_repairs=args.max_repairs)
        except Exception as e:                      # never lose the finished detection/explanation results
            print(f"[Ablation] FAILED ({type(e).__name__}: {e}). Re-run the same command: cached Gemini answers are reused.")
            ablation_results = {"error": str(e)}
    elif args.ablation:
        print("[Ablation] skipped in --fast mode.")

    # ── plots ───────────────────────────────────────────────────────
    best_i = int(np.argmax([e["faithfulness"]["fidelity_plus"] for e in explanations]))
    save_all_plots(score_dict={"DOMINANT": ts_dom, "SL-GAD": ts_slgad}, labels=labels,
                   losses_dict={"DOMINANT": losses_dom, "SL-GAD": losses_slgad},
                   faith_dict={"SL-GAD+GNNExplainerV2": faith}, out_dir=args.out_dir,
                   node_scores_dict={"SL-GAD": alerts[best_i]["node_z"]}, graph_data=graph_data, explanations=explanations)

    # ── JSON outputs ────────────────────────────────────────────────
    def pack_det(met, eta):
        return {**met, "eTaP": eta["eTaP"], "eTaR": eta["eTaR"], "eTaF1": eta["eTaF1"],
                "event_f1_definition": "event-overlap F1 (event detected if any predicted timestamp overlaps it); not official eTaPR"}
    results = {
        "version": "v4 (paper-aligned: window snapshots, GNN-only scoring, claim verification, Gemini)",
        "dataset": "SWaT", "data_source": data_source, "scoring_mode": args.scoring,
        "config": {"window": args.window, "stride": args.stride, "corr_threshold": args.corr_threshold,
                   "graph": graph_data.graph_info, "epochs": args.epochs, "batch_snapshots": args.batch_snapshots,
                   "steps_per_epoch": args.steps_per_epoch, "node_agg_topk": args.node_agg_topk,
                   "threshold_quantile": args.threshold_quantile, "point_adjust": args.point_adjust,
                   "explainer": {"epochs": DEFAULT_EXPLAINER_EPOCHS, "lr": 0.02, "size_coef": 0.005, "entropy_coef": 1.0,
                                 "top_k_edges": args.top_k, "restarts": 3, "hops": DEFAULT_EXPLAIN_HOPS},
                   "seed": args.seed, "n_train_steps": int(T_tr), "n_test_steps": int(T_te)},
        "n_sensors": int(N_SENSORS), "n_anomalies": int(labels.sum()), "anomaly_ratio": round(float(labels.mean()), 4),
        "feature_dim": int(in_dim),
        "DOMINANT": pack_det(met_dom, eta_dom), "SL-GAD": pack_det(met_slgad, eta_slgad),
        "event_coverage_SL-GAD": coverage, "threshold_sensitivity_SL-GAD": sens,
        "faithfulness": faith, "explanation_auc": {"value": expl_auc, "interpretation": "auxiliary plant-stage alignment only"},
        "intervention_analysis": interventions,
        "hallucination": halluc_by_model, "grounding_trials": trials_by_model,
        "llm_config": {"provider": provider, "models": models_list, "temperature": DEFAULT_GEMINI_TEMPERATURE,
                       "verification": not args.no_verify, "max_repairs": args.max_repairs},
        "computational_overhead": overhead, "ablation": ablation_results,
        "llm_runtime": {"fallback_models": LLM_RUNTIME["fallback_models"], "thinking_level": LLM_RUNTIME["thinking_level"],
                        "n_retries": sum(1 for e in LLM_RUNTIME["events"] if e["event"] == "retry"),
                        "n_fallback_model_calls": sum(1 for e in LLM_RUNTIME["events"] if e["event"] == "fallback_model_used"),
                        "n_cache_hits": sum(1 for e in LLM_RUNTIME["events"] if e["event"] == "cache_hit"),
                        "all_calls_used_primary_model": not any(e["event"] == "fallback_model_used" for e in LLM_RUNTIME["events"])},
        "alerts": [{"sensor": SWAT_SENSOR_NAMES[a["node_idx"]], "node_idx": a["node_idx"], "window_start": a["window_start"],
                    "window_end": a["window_end"], "in_labeled_attack": a["in_labeled_attack"]} for a in alerts],
    }
    with open(os.path.join(args.out_dir, "results_swat.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=_py)
    alerts_out = []
    for i, (a, p, e) in enumerate(zip(alerts, payloads, explanations)):
        rec = {"sensor": SWAT_SENSOR_NAMES[a["node_idx"]], "node_idx": a["node_idx"], "window_start": a["window_start"],
               "window_end": a["window_end"], "in_labeled_attack": a["in_labeled_attack"], "payload": p,
               "faithfulness": e["faithfulness"], "llm": {}}
        for m, res in llm_by_model.items():
            r = res[i]
            rec["llm"][m] = {k: r[k] for k in ("explanation_raw", "explanation", "verification_raw", "verification",
                                               "repairs_used", "source", "inference_ms")}
        alerts_out.append(rec)
    with open(os.path.join(args.out_dir, "alerts_swat.json"), "w", encoding="utf-8") as f:
        json.dump(alerts_out, f, indent=2, default=_py)

    # ── paper values ────────────────────────────────────────────────
    h_raw = halluc_first.get("hallucination_rate")
    h_fin = halluc_by_model.get(first, {}).get("final", {}).get("hallucination_rate")
    print("\n" + "=" * 74); print("  VALUES TO PUT IN THE PAPER (all measured in this run)"); print("=" * 74)
    print(f"  data source          : {data_source}   scoring={args.scoring}")
    print(f"  SL-GAD  Pre/Rec/F1   : {met_slgad['Pre']} / {met_slgad['Rec']} / {met_slgad['F1']}   ROC-AUC={met_slgad['ROC-AUC']}  AP={met_slgad['AP']}")
    print(f"  SL-GAD  Event-F1     : {eta_slgad['eTaF1']}  (eTaP={eta_slgad['eTaP']}, eTaR={eta_slgad['eTaR']}; overlap-based)")
    print(f"  DOMINANT Pre/Rec/F1  : {met_dom['Pre']} / {met_dom['Rec']} / {met_dom['F1']}   ROC-AUC={met_dom['ROC-AUC']}  Event-F1={eta_dom['eTaF1']}")
    print(f"  Fid+ (mean±std)      : {faith['Fidelity+_mean']} ± {faith['Fidelity+_std']}   random-edge baseline={faith['Fidelity+_random_baseline_mean']}")
    print(f"  Fid-                 : {faith['Fidelity-_mean']}   Sparsity={faith['Sparsity_mean']}")
    print(f"  Halluc (raw/final)   : {h_raw} / {h_fin}   [{first}]  reportable={halluc_first.get('reportable')}")
    if ablation_results and ablation_results["reduction"].get("A_vs_U"):
        print(f"  Reduction vs U       : {ablation_results['reduction']['A_vs_U']}")
    n_fail = sum(1 for m_, res_ in llm_by_model.items() for r_ in res_ if r_["api_call_status"] == "fallback")
    if n_fail:
        print(f"  !! {n_fail} Gemini call(s) FAILED after all retries (server overloaded). Just re-run the SAME command: "
              f"finished answers are cached in {args.out_dir}/llm_cache and only the missing ones are requested again.")
    if any(e["event"] == "fallback_model_used" for e in LLM_RUNTIME["events"]):
        print("  !! A fallback model answered some calls: do NOT report these as a single-model result (see results_swat.json -> llm_runtime).")
    if ablation_results and ablation_results.get("reduction", {}).get("sensor_ref_macro"):
        print(f"  Macro sensor-reference rate (abstract metric): {ablation_results['reduction']['sensor_ref_macro']}")
    print(f"  latency/alert (ms)   : explainer={overhead['explainer_ms_per_alert_incl_payload']}  LLM+verify={overhead['llm_ms_per_alert_incl_verification']}  total={overhead['end_to_end_ms_per_alert']}")
    print(f"  hardware             : {hardware['platform']}  cpu_count={hardware['cpu_count']}  GPU used={hardware['gpu_used']}")
    print(f"  files                : {args.out_dir}/results_swat.json, alerts_swat.json, predictions_swat.npz, *.png")
    print(f"  total wall time      : {time.time() - t_run0:.0f}s")
    if data_source == "synthetic":
        print("  *** SYNTHETIC DATA: do not report these numbers as SWaT results. ***")
    if provider == "mock":
        print("  *** MOCK LLM: do not report any hallucination number. ***")
    print("=" * 74)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="StructXAI: SWaT anomaly detection + verified Gemini explanations")
    ap.add_argument("--swat_csv", type=str, default=None, help="SWaT ATTACK csv (labels needed)")
    ap.add_argument("--normal_csv", type=str, default=None, help="SWaT NORMAL csv (training data)")
    ap.add_argument("--api_key", type=str, default=None, help="Gemini key (or env GEMINI_API_KEY / GOOGLE_API_KEY)")
    ap.add_argument("--gemini_model", type=str, default=None)
    ap.add_argument("--gemini_models", type=str, default=None, help="comma list = several LLM backends")
    ap.add_argument("--llm_provider", type=str, default=DEFAULT_LLM_PROVIDER, choices=["gemini", "mock"])
    ap.add_argument("--llm_trials", type=int, default=DEFAULT_LLM_TRIALS)
    ap.add_argument("--fallback_models", type=str, default="gemini-2.5-flash,gemini-2.5-flash-lite",
                    help="comma list tried only if the main model stays unavailable (503/429); '' disables")
    ap.add_argument("--thinking_level", type=str, default=None, help="e.g. medium (Gemini 3 thinking level)")
    ap.add_argument("--llm_retries", type=int, default=7, help="retries per model (exponential backoff, ~3s..60s)")
    ap.add_argument("--no_cache", action="store_true", help="do not reuse cached Gemini answers")
    ap.add_argument("--no_verify", action="store_true", help="disable the verification/repair layer")
    ap.add_argument("--max_repairs", type=int, default=DEFAULT_VERIFY_MAX_REPAIRS)
    ap.add_argument("--scoring", type=str, default=DEFAULT_SCORING, choices=["gnn", "legacy_fusion"])
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    ap.add_argument("--corr_threshold", type=float, default=DEFAULT_CORR_THRESHOLD)
    ap.add_argument("--batch_snapshots", type=int, default=DEFAULT_BATCH_SNAPSHOTS)
    ap.add_argument("--steps_per_epoch", type=int, default=DEFAULT_STEPS_PER_EPOCH)
    ap.add_argument("--node_agg_topk", type=int, default=DEFAULT_NODE_AGG_TOPK)
    ap.add_argument("--alert_min_gap", type=int, default=DEFAULT_ALERT_MIN_GAP)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    ap.add_argument("--n_explain", type=int, default=DEFAULT_N_EXPLAIN)
    ap.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--threshold_quantile", type=float, default=DEFAULT_THRESHOLD_QUANTILE)
    ap.add_argument("--point_adjust", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="outputs")
    main(ap.parse_args())
