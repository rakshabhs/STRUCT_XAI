"""LLM backend (Google Gemini via `google-genai`) with constrained prompting + verification.

modes
  grounded       : constrained prompt, evidence subgraph JSON injected (StructXAI)
  unconstrained  : baseline, the LLM only gets the central sensor name and score
providers
  gemini : live API (the only provider whose output is reportable)
  mock   : deterministic offline stub for smoke-testing the pipeline (NEVER reportable)
"""
import os, re, json, time, random, hashlib
from config import (DEFAULT_LLM_PROVIDER, DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TEMPERATURE,
                    DEFAULT_GEMINI_MAX_RETRIES, DEFAULT_VERIFY_MAX_REPAIRS)
from llm.prompts import (SYSTEM_PROMPT_SWAT, USER_TEMPLATE_SWAT, SYSTEM_PROMPT_UNCONSTRAINED,
                         USER_TEMPLATE_UNCONSTRAINED, REPAIR_TEMPLATE, OUTPUT_SCHEMA)
from llm.verification import verify_explanation, repair_instruction

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_NON_RETRYABLE_STATUS = {401, 403, 404}
MAX_OUTPUT_TOKENS = 2048          # JSON answer + (for thinking models) reasoning budget


def _classify_gemini_error(exc):
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code, code not in _NON_RETRYABLE_STATUS
    msg = str(exc)
    if "DEADLINE_EXCEEDED" in msg or "timed out" in msg.lower() or "timeout" in msg.lower():
        return None, True
    for s in _NON_RETRYABLE_STATUS:
        if str(s) in msg: return s, False
    for s in _RETRYABLE_STATUS:
        if str(s) in msg: return s, True
    return None, True


def build_messages(payload, mode="grounded"):
    p_clean = {k: v for k, v in payload.items() if k != "edge_list_text"}
    fill = {"{{payload_json}}": json.dumps(p_clean, indent=2),
            "{{edge_list}}": payload.get("edge_list_text", "(none)"),
            "{{central_node}}": str(payload["central_node"]),
            "{{central_sensor}}": str(payload.get("sensor_name", payload["central_node"])),
            "{{central_score}}": str(payload["central_node_score"]),
            "{{schema}}": OUTPUT_SCHEMA}
    if mode == "unconstrained":
        system, user = SYSTEM_PROMPT_UNCONSTRAINED, USER_TEMPLATE_UNCONSTRAINED
    else:
        system, user = SYSTEM_PROMPT_SWAT, USER_TEMPLATE_SWAT
    for k, v in fill.items():
        user = user.replace(k, v)
    return system, user


def _mock_generate(payload, mode, repair):
    """Deterministic offline stub. Odd-numbered nodes get one injected hallucination that the
    verification/repair loop is expected to catch. Output is flagged source='mock'."""
    nodes = payload.get("nodes", []); edges = payload.get("edges", [])
    tgt = payload.get("sensor_name", "?")
    names = [n["sensor_name"] for n in nodes]
    if mode == "unconstrained":
        out = {"physical_topology": f"{tgt} is linked to LIT999 and FIT701 in P2.",
               "anomaly_evidence": f"{tgt} shows a pump fault with score 9.99.",
               "classification": "Structural", "confidence": "Medium",
               "cited_sensors": [tgt, "LIT999", "FIT701"], "cited_edges": [f"{tgt}->LIT999"]}
        return json.dumps(out)
    first = edges[0] if edges else None
    cited_e = []
    topo = f"{tgt} is part of an evidence subgraph with {len(names)} sensors."
    if first:
        a = re.search(r"\(([^)]+)\)", first["source"]).group(1); b = re.search(r"\(([^)]+)\)", first["target"]).group(1)
        cited_e = [f"{a}->{b}"]
        topo += f" The most important edge is {a} → {b} (importance={first['importance']})."
    cross = payload.get("cross_process_edges", 0)
    evid = (f"{tgt} has score {payload['central_node_score']}. "
            + ("Cross-process edges are present." if cross else "No cross-process edges are present.")
            + " The physical cause is insufficient evidence.")
    cited = [n for n in names][:4]
    if int(re.sub(r"\D", "", payload["central_node"]) or 0) % 2 == 1 and not repair:
        evid += " The stuck valve MV999 is the likely cause."; cited.append("MV999")
    out = {"physical_topology": topo, "anomaly_evidence": evid,
           "classification": "Structural" if cross else "Contextual",
           "confidence": "Medium", "cited_sensors": cited, "cited_edges": cited_e}
    return json.dumps(out)


# ── runtime settings shared by all calls (set once from main.py) ─────────────
LLM_RUNTIME = {"fallback_models": [], "thinking_level": None, "cache_dir": None, "max_retries": 7,
               "events": []}      # events: every retry / fallback / cache-hit, saved to results


def configure_runtime(fallback_models=None, thinking_level=None, cache_dir=None, max_retries=None):
    LLM_RUNTIME["fallback_models"] = [m for m in (fallback_models or []) if m]
    LLM_RUNTIME["thinking_level"] = thinking_level
    LLM_RUNTIME["cache_dir"] = cache_dir
    if max_retries is not None: LLM_RUNTIME["max_retries"] = max_retries
    if cache_dir: os.makedirs(cache_dir, exist_ok=True)


def _cache_path(model, system, user):
    d = LLM_RUNTIME["cache_dir"]
    if not d: return None
    h = hashlib.sha256(json.dumps([model, system, user, LLM_RUNTIME["thinking_level"],
                                   DEFAULT_GEMINI_TEMPERATURE]).encode("utf-8")).hexdigest()[:40]
    return os.path.join(d, h + ".json")


def _call_once(client, model, system, user):
    kwargs = dict(system_instruction=system, temperature=DEFAULT_GEMINI_TEMPERATURE,
                  max_output_tokens=MAX_OUTPUT_TOKENS, response_mime_type="application/json")
    lvl = LLM_RUNTIME["thinking_level"]
    if lvl:
        try:
            kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_level=lvl)
        except Exception:
            pass     # SDK/model without thinking_level: continue without it
    try:
        resp = client.models.generate_content(model=model, contents=user,
                                              config=genai_types.GenerateContentConfig(**kwargs))
    except Exception as e:
        # a model that rejects thinking_level -> retry once without it
        if "thinking" in str(e).lower() and "thinking_config" in kwargs:
            kwargs.pop("thinking_config")
            resp = client.models.generate_content(model=model, contents=user,
                                                  config=genai_types.GenerateContentConfig(**kwargs))
        else:
            raise
    return (resp.text or "").strip()


def generate_explanation(payload, api_key=None, model=None, provider=None, max_retries=None,
                         mode="grounded", repair_instruction_text=None, use_cache=True):
    """Return (text, status, error, model_used). status: 'success' | 'mock' | 'fallback'.
    NEVER raises for API problems: 503/429/timeouts are retried with exponential backoff + jitter,
    then the configured fallback models are tried; successful answers are cached on disk so a re-run
    resumes instead of repeating calls."""
    provider = provider or DEFAULT_LLM_PROVIDER
    system, user = build_messages(payload, mode)
    if repair_instruction_text:
        user = REPAIR_TEMPLATE.replace("{{original_user_message}}", user).replace("{{instruction}}", repair_instruction_text)
    if provider == "mock":
        return _mock_generate(payload, mode, bool(repair_instruction_text)), "mock", None, "mock"

    key = api_key or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
    if not key:
        return "", "fallback", "No Gemini API key: pass --api_key or set GEMINI_API_KEY / GOOGLE_API_KEY.", None
    if not HAS_GENAI:
        return "", "fallback", "google-genai package is not installed (pip install google-genai)", None
    primary = model or DEFAULT_GEMINI_MODEL
    retries = LLM_RUNTIME["max_retries"] if max_retries is None else max_retries
    try:
        client = genai.Client(api_key=key, http_options=genai_types.HttpOptions(timeout=90000))
    except Exception as e:
        return "", "fallback", f"{type(e).__name__}: {e}", None
    last_err = None
    for m in [primary] + [x for x in LLM_RUNTIME["fallback_models"] if x != primary]:
        cp = _cache_path(m, system, user) if use_cache else None
        if cp and os.path.exists(cp):
            try:
                txt = json.load(open(cp, encoding="utf-8"))["text"]
                if txt:
                    LLM_RUNTIME["events"].append({"event": "cache_hit", "model": m}); return txt, "success", None, m
            except Exception:
                pass
        for attempt in range(retries + 1):
            try:
                text = _call_once(client, m, system, user)
                if not text:
                    last_err = f"{m}: empty response body"
                    if attempt < retries: time.sleep(2); continue
                    break
                if cp:
                    json.dump({"text": text, "model": m}, open(cp, "w", encoding="utf-8"))
                if m != primary:
                    LLM_RUNTIME["events"].append({"event": "fallback_model_used", "primary": primary, "used": m})
                return text, "success", None, m
            except Exception as e:
                status, retryable = _classify_gemini_error(e)
                last_err = f"{m}: {type(e).__name__}: {e}"
                LLM_RUNTIME["events"].append({"event": "retry", "model": m, "status": status, "attempt": attempt + 1})
                wait = min(3 * (2 ** attempt), 60) * (0.75 + 0.5 * random.random())
                print(f"[Gemini] {m} attempt {attempt + 1}/{retries + 1} failed (status={status}); "
                      f"{'retrying in %.0fs' % wait if retryable and attempt < retries else 'giving up on this model'}")
                if not retryable or attempt == retries: break
                time.sleep(wait)
        print(f"[Gemini] model '{m}' unavailable -> trying next fallback" if m != ([primary] + LLM_RUNTIME['fallback_models'])[-1] else "")
    return "", "fallback", last_err, None


def explain_one(payload, api_key=None, model=None, provider=None, max_retries=None,
                mode="grounded", verify=False, max_repairs=DEFAULT_VERIFY_MAX_REPAIRS, use_cache=True):
    """Generate -> verify -> (optionally) repair.  Never raises.

    explanation_raw / verification_raw : first LLM answer and its claim report  (= 'No Verification')
    explanation     / verification     : final answer after the verification layer (= 'Full StructXAI')
    max_repairs=0 -> the verifier only FLAGS unsupported claims and does not rewrite the text."""
    t0 = time.time()
    try:
        text, status, err, used = generate_explanation(payload, api_key, model, provider, max_retries, mode, use_cache=use_cache)
    except Exception as e:                                   # defensive: never crash the run
        text, status, err, used = "", "fallback", f"{type(e).__name__}: {e}", None
    live = status in ("success", "mock")
    rep_raw = verify_explanation(text, payload) if live else None
    final_text, rep_final, repairs, repair_status = text, rep_raw, 0, None
    if live and verify and max_repairs > 0 and rep_raw["n_unsupported"] > 0:
        cur_rep = rep_raw
        for _ in range(max_repairs):
            instr = repair_instruction(cur_rep)
            try:
                t2, st2, e2, _u = generate_explanation(payload, api_key, model, provider, max_retries, mode, instr, use_cache=use_cache)
            except Exception as e:
                t2, st2, e2 = "", "fallback", str(e)
            repairs += 1; repair_status = st2
            if st2 not in ("success", "mock"): err = err or e2; break
            r2 = verify_explanation(t2, payload)
            if r2["n_unsupported"] <= cur_rep["n_unsupported"]:
                final_text, cur_rep = t2, r2
            if cur_rep["n_unsupported"] == 0: break
        rep_final = cur_rep
    return {"explanation_raw": text, "explanation": final_text,
            "verification_raw": rep_raw, "verification": rep_final,
            "repairs_used": repairs, "repair_status": repair_status,
            "source": "api" if status == "success" else ("mock" if status == "mock" else "template"),
            "api_call_status": status, "api_error": err, "mode": mode, "model_used": used,
            "inference_ms": round((time.time() - t0) * 1000, 1)}


def explain_top_anomalies(explanations, payloads, api_key=None, n_top=5, model=None, provider=None,
                          max_retries=None, mode="grounded", verify=False,
                          max_repairs=DEFAULT_VERIFY_MAX_REPAIRS, use_cache=True):
    provider = provider or DEFAULT_LLM_PROVIDER
    results = []
    for payload in payloads[:n_top]:
        print(f"\n  [LLM:{mode}{'+verify' if verify else ''}]  {payload.get('sensor_name')} "
              f"(score={payload['central_node_score']:.4f}) ...")
        r = explain_one(payload, api_key, model, provider, max_retries, mode, verify, max_repairs, use_cache)
        r.update({"node_idx": payload["central_node"], "sensor_name": payload.get("sensor_name", ""),
                  "score": payload["central_node_score"], "payload": payload,
                  "model": model or (DEFAULT_GEMINI_MODEL if provider == "gemini" else provider)})
        vr = r["verification_raw"]; vf = r["verification"]
        info = "" if vr is None else (f"claims={vr['n_total']} unsupported raw={vr['n_unsupported']} "
                                      f"final={vf['n_unsupported']} repairs={r['repairs_used']}")
        print(f"  [LLM]  status={r['api_call_status']}  model={r.get('model_used')}  {r['inference_ms']:.0f}ms  {info}"
              + (f"\n  [LLM]  FAILED: {r['api_error']}" if r['api_call_status'] == 'fallback' else ""))
        results.append(r)
    return results
