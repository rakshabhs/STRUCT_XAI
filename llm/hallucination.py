"""Hallucination metrics.

Primary (paper Eq. 7): claim-level  Halluc = N_unsup / N_total  against the evidence subgraph S_i,
computed by llm.verification (rule-based atomic-claim matching).  Only LIVE Gemini output is
reportable; template/mock output is excluded unless explicitly allowed (smoke tests only).
Secondary: cited sensors vs. data-derived ground-truth anomalous sensors (get_ground_truth_anomaly_sensors).
"""
import os, json
import numpy as np
from config import DEFAULT_LLM_PROVIDER
from llm.llm_client import explain_top_anomalies, HAS_GENAI
from llm.verification import verify_explanation, pooled_rate, parse_llm_json, TOKEN_RE, _resolve, macro_sensor_rate


def compute_hallucination_rate(llm_results, payloads=None, stage="raw", include_sources=("api",)):
    """Pooled claim-level rate over `llm_results` (outputs of explain_top_anomalies).
    stage='raw' -> first LLM answer (no verification); stage='final' -> after verification/repair."""
    evaluated = [r for r in llm_results if r.get("source") in include_sources
                 and r.get("verification_raw") is not None]
    if not evaluated:
        print("  [Grounding] No live API outputs: hallucination rate is not reported.")
        return {"hallucination_rate": None, "per_explanation": [], "explanations_with_halluc": 0,
                "n_evaluated": 0, "reportable": False}
    key = "verification_raw" if stage == "raw" else "verification"
    reports = [r[key] for r in evaluated]
    pr = pooled_rate(reports)
    print(f"  [Hallucination:{stage}]  Halluc={pr['hallucination_rate']}  "
          f"({pr['n_unsupported_claims']}/{pr['n_total_claims']} claims unsupported, "
          f"{pr['explanations_with_unsupported']}/{pr['n_explanations']} explanations affected)")
    return {"hallucination_rate": pr["hallucination_rate"], "stage": stage,
            "n_unsupported_claims": pr["n_unsupported_claims"], "n_total_claims": pr["n_total_claims"],
            "per_explanation": pr["per_explanation_rate"],
            "explanations_with_halluc": pr["explanations_with_unsupported"],
            "n_evaluated": pr["n_explanations"], "json_parse_rate": pr["json_parse_rate"],
            "macro_sensor_reference_rate": macro_sensor_rate(reports),
            "reportable": all(r.get("source") == "api" for r in evaluated)}


def repeated_grounding_evaluation(explanations, payloads, api_key, n_top=5, n_trials=3, model=None,
                                  provider=None, max_retries=None, verify=True, max_repairs=1,
                                  mode="grounded"):
    """Repeat the live temperature-0 experiment; report raw and post-verification rate per trial."""
    provider = provider or DEFAULT_LLM_PROVIDER
    available = (provider == "mock") or (bool(api_key or os.environ.get("GEMINI_API_KEY", "")
                                              or os.environ.get("GOOGLE_API_KEY", "")) and HAS_GENAI)
    n_req = max(1, n_trials)
    if not available:
        return {"n_requested_trials": n_req, "n_successful_trials": 0, "n_failed_trials": n_req,
                "n_valid_trials_for_stats": 0, "reportable": False,
                "reason": "Live Gemini API key required; template output excluded."}
    src = ("api", "mock") if provider == "mock" else ("api",)
    raw_rates, fin_rates, records, ok, bad = [], [], [], 0, 0
    for t in range(n_req):
        print(f"  [Grounding trial] {t + 1}/{n_req}")
        try:
            outs = explain_top_anomalies(explanations, payloads, api_key=api_key, n_top=n_top, model=model,
                                         provider=provider, max_retries=max_retries, mode=mode,
                                         verify=verify, max_repairs=max_repairs, use_cache=False)
        except Exception as e:
            bad += 1; records.append({"trial": t, "status": "failed", "error": str(e)}); continue
        n_live = sum(1 for o in outs if o.get("source") in src)
        if n_live == 0:
            bad += 1
            errs = sorted({o.get("api_error") for o in outs if o.get("api_error")})
            records.append({"trial": t, "status": "failed", "error": "; ".join(errs) or "no live output"}); continue
        raw = compute_hallucination_rate(outs, stage="raw", include_sources=src)
        fin = compute_hallucination_rate(outs, stage="final", include_sources=src)
        ok += 1; raw_rates.append(raw["hallucination_rate"]); fin_rates.append(fin["hallucination_rate"])
        records.append({"trial": t, "status": "success", "raw_rate": raw["hallucination_rate"],
                        "final_rate": fin["hallucination_rate"], "n_claims": raw["n_total_claims"],
                        "n_live_explanations": n_live})
    res = {"n_requested_trials": n_req, "n_successful_trials": ok, "n_failed_trials": bad,
           "n_valid_trials_for_stats": len(raw_rates), "per_trial": records,
           "reportable": len(raw_rates) > 0 and provider != "mock"}
    if raw_rates:
        for nm, v in (("raw", raw_rates), ("final", fin_rates)):
            res[f"mean_{nm}_rate"] = round(float(np.mean(v)), 4)
            res[f"std_{nm}_rate"] = round(float(np.std(v)), 4)
            res[f"min_{nm}_rate"] = round(float(np.min(v)), 4)
            res[f"max_{nm}_rate"] = round(float(np.max(v)), 4)
    else:
        res["reason"] = "No valid live Gemini trials."
    return res


# ── Secondary metric: cited sensors vs. data-derived ground-truth anomalous sensors ──
def extract_cited_sensors(explanation_text):
    parsed = parse_llm_json(explanation_text)
    if parsed is not None and isinstance(parsed.get("cited_sensors"), list):
        return [str(s).strip() for s in parsed["cited_sensors"] if str(s).strip()], "json"
    toks = TOKEN_RE.findall((explanation_text or "").upper())
    return list(dict.fromkeys(toks)), "regex_fallback"


def compute_hallucination_rate_vs_ground_truth(llm_results, ground_truth, sensor_names,
                                               stage="final", include_sources=("api",)):
    """unsupported cited sensors / cited sensors, where 'supported' = sensor is in the
    data-derived ground-truth anomalous-sensor set (|z|>=z_thresh during attacks)."""
    ev = [r for r in llm_results if r.get("source") in include_sources]
    if not ev:
        return {"hallucination_rate": None, "per_explanation": [], "n_evaluated": 0, "reportable": False}
    gt = set(int(i) for i in ground_truth.get("sensor_indices", []))
    per, uns_tot, cit_tot = [], 0, 0
    for r in ev:
        text = r["explanation"] if stage == "final" else r["explanation_raw"]
        cited, mode = extract_cited_sensors(text)
        idx, unresolved = set(), set()
        for t in cited:
            for tok in (TOKEN_RE.findall(t.upper()) or [t.upper()]):
                name, _ = _resolve(tok)
                (idx.add(sensor_names.index(name)) if name else unresolved.add(tok))
        uns = [i for i in idx if i not in gt]; n_c = len(idx) + len(unresolved); n_u = len(uns) + len(unresolved)
        uns_tot += n_u; cit_tot += n_c
        per.append({"node_idx": r.get("node_idx"), "n_cited": n_c, "n_unsupported": n_u,
                    "hallucination_rate": round(n_u / n_c, 4) if n_c else None, "extraction_mode": mode})
    return {"hallucination_rate": round(uns_tot / cit_tot, 4) if cit_tot else None,
            "n_cited": cit_tot, "n_unsupported": uns_tot, "per_explanation": per,
            "n_evaluated": len(ev), "n_ground_truth_sensors": len(gt),
            "ground_truth_sensor_names": sorted(ground_truth.get("sensor_names", [])),
            "reportable": all(r.get("source") == "api" for r in ev)}
