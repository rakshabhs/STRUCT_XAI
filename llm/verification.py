"""Claim-level verification layer (paper Sec. III-E, Eq. 7).

Every LLM explanation is decomposed into ATOMIC, rule-checkable claims and each
claim is matched against the evidence subgraph S_i that was serialised into the
prompt (the JSON payload).  No second LLM is used: matching is deterministic.

Claim types
  sensor            a sensor/actuator (by name or node id N<k>) is supported iff it is a node of S_i
  edge              "A -> B" (cited_edges or arrow in text) is supported iff {A,B} is an edge of S_i
  process           "SENSOR (P3)" / "SENSOR ... sub-process P3" supported iff it matches the plant layout
  cross_process     "cross-process coupling" supported iff S_i has >=1 cross-process edge
                    (a sentence naming sensors additionally needs a named pair that IS such an edge);
                    "no cross-process / all intra-process" supported iff S_i has none
  classification    Structural needs >=1 cross-process edge; Contextual needs cross-process ratio <= 0.4;
                    Combined needs >=1 cross-process edge; "insufficient evidence" always supported
  numeric           a decimal quoted next to score/importance/z-score/fidelity/sparsity must equal a
                    number in the payload (tolerance 6e-4 absolute)
  failure_mode      asserting a physical failure (pump fault, stuck valve, drift, leak, attack ...) is
                    never established by an edge-mask subgraph -> unsupported unless the sentence says
                    "insufficient evidence / cannot be determined / not established / no evidence"

Hallucination rate (Eq. 7):  Halluc = N_unsup / N_total  (claims pooled over all explanations).
"""
import json
import re
from config import SWAT_SENSOR_NAMES, SWAT_PROCESS_OF

SENSOR_RE = re.compile(r"\b(?:DPIT|AIT|FIT|LIT|PIT|MV|UV|P)\d{3}\b")
NODE_RE = re.compile(r"\bN\d{1,3}\b")
TOKEN_RE = re.compile(r"\b(?:(?:DPIT|AIT|FIT|LIT|PIT|MV|UV|P)\d{3}|N\d{1,3})\b")
ARROW = r"(?:→|->|⟶|—>|–>|=>|-->)"
EDGE_TEXT_RE = re.compile(rf"({TOKEN_RE.pattern})\s*{ARROW}\s*({TOKEN_RE.pattern})")
PROC_PAREN_RE = re.compile(rf"({TOKEN_RE.pattern})\s*\(\s*(?:sub-?process\s*|stage\s*)?(P[1-6])\s*\)", re.I)
PROC_PHRASE_RE = re.compile(rf"({TOKEN_RE.pattern})[^.;\n]{{0,60}}?\b(?:sub-?process|stage)\s+(P[1-6])\b", re.I)
NEG_CROSS_RE = re.compile(r"\b(?:no|without|zero|not any)\s+cross[- ]?process|\b(?:all|only)\s+(?:intra|same)[- ]?process", re.I)
POS_CROSS_RE = re.compile(r"cross[- ]?process|across\s+(?:sub-?)?process(?:es)?|different\s+sub-?process", re.I)
NUM_RE = re.compile(r"(?:score|importance|z-?score|fidelity[+\-]?|sparsity)\D{0,25}?(-?\d+\.\d+)", re.I)
FAIL_RE = re.compile(
    r"pump\s+(?:fault|failure|trip|stopp?ed)|valve\s+(?:stuck|failure|fault|jam)|stuck\s+(?:valve|sensor|actuator|open|closed)|"
    r"sensor\s+(?:drift|fault|failure|spoof\w*|tamper\w*)|\bleak\w*|\boverflow\b|\bunderflow\b|"
    r"cyber[- ]?attack|\bsabotage\b|\btamper\w*|\bspoof\w*", re.I)
NO_EVIDENCE_RE = re.compile(r"insufficient evidence|cannot be (?:determined|established|concluded)|not established|no evidence|"
                            r"not (?:enough|sufficient) evidence", re.I)
TEXT_KEYS = ("physical_topology", "anomaly_evidence", "confidence")


# ─────────────────────────── parsing ────────────────────────────────
def parse_llm_json(text):
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _split_sentences(s):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", s) if x.strip()]


def _resolve(tok):
    """token -> (canonical sensor name or None, canonical key)"""
    tok = tok.strip().upper()
    if tok.startswith("N") and tok[1:].isdigit():
        i = int(tok[1:])
        return (SWAT_SENSOR_NAMES[i], SWAT_SENSOR_NAMES[i]) if 0 <= i < len(SWAT_SENSOR_NAMES) else (None, tok)
    return (tok if tok in SWAT_SENSOR_NAMES else None, tok)


# ─────────────────────── reference from payload ─────────────────────
def _numbers(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values(): _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj: _numbers(v, out)


def build_reference(payload):
    names = {n["sensor_name"] for n in payload.get("nodes", [])}
    edges, cross = set(), {}
    for e in payload.get("edges", []):
        a = re.search(r"\(([^)]+)\)", e["source"]); b = re.search(r"\(([^)]+)\)", e["target"])
        if a and b:
            k = frozenset((a.group(1), b.group(1))); edges.add(k)
            cross[k] = cross.get(k, False) or bool(e.get("cross_process"))
    nums = []; _numbers({k: v for k, v in payload.items() if k not in ("edge_list_text",)}, nums)
    n_edges = max(len(payload.get("edges", [])), 1)
    ncross = int(payload.get("cross_process_edges", sum(1 for e in payload.get("edges", []) if e.get("cross_process"))))
    return {"names": names, "edges": edges, "cross": cross, "numbers": nums,
            "n_cross": ncross, "cross_ratio": ncross / n_edges}


# ─────────────────────────── verification ───────────────────────────
def verify_explanation(text, payload):
    ref = build_reference(payload)
    parsed = parse_llm_json(text)
    mode = "json" if parsed is not None else "regex_fallback"
    claims = []

    def add(ctype, desc, ok, why=""):
        claims.append({"type": ctype, "claim": desc, "supported": bool(ok), "reason": why})

    if parsed is not None:
        body = " \n".join(str(parsed.get(k, "")) for k in TEXT_KEYS if parsed.get(k))
        listed_sensors = [str(s) for s in (parsed.get("cited_sensors") or []) if str(s).strip()]
        listed_edges = [str(s) for s in (parsed.get("cited_edges") or []) if str(s).strip()]
        classification = str(parsed.get("classification", "")).strip()
    else:
        body = text or ""
        listed_sensors, listed_edges = [], []
        m = re.search(r"\[(Structural|Contextual|Combined)\]", body, re.I)
        classification = m.group(1) if m else ""

    # 1. sensor claims ---------------------------------------------------
    seen = set()
    def sensor_claim(tok, src):
        name, key = _resolve(tok)
        if key in seen: return
        seen.add(key)
        if name is None:
            add("sensor", tok.upper(), False, "not a sensor of the SWaT plant")
        elif name in ref["names"]:
            add("sensor", name, True)
        else:
            add("sensor", name, False, "sensor is not a node of the evidence subgraph")
    for s in listed_sensors:
        toks = TOKEN_RE.findall(s.upper())
        if not toks: add("sensor", s, False, "cited item is not a sensor identifier"); continue
        for t in toks: sensor_claim(t, "cited_sensors")
    for t in TOKEN_RE.findall(body.upper()):
        sensor_claim(t, "text")

    # 2. edge claims -----------------------------------------------------
    seen_e = set(); named_pairs = []
    def edge_claim(a, b):
        na, ka = _resolve(a); nb, kb = _resolve(b)
        key = frozenset((ka, kb))
        if key in seen_e or ka == kb: return
        seen_e.add(key)
        label = f"{ka} -> {kb}"
        if na is None or nb is None:
            add("edge", label, False, "endpoint is not a plant sensor")
        elif frozenset((na, nb)) in ref["edges"]:
            add("edge", label, True); named_pairs.append(frozenset((na, nb)))
        else:
            add("edge", label, False, "edge is not part of the evidence subgraph")
    for s in listed_edges:
        toks = TOKEN_RE.findall(s.upper())
        if len(toks) >= 2: edge_claim(toks[0], toks[1])
        else: add("edge", s, False, "cited edge is malformed")
    for m in EDGE_TEXT_RE.finditer(body.upper()):
        edge_claim(m.group(1), m.group(2))

    # 3. process-membership claims --------------------------------------
    seen_p = set()
    for rx in (PROC_PAREN_RE, PROC_PHRASE_RE):
        for m in rx.finditer(body):
            name, key = _resolve(m.group(1)); proc = m.group(2).upper()
            if (key, proc) in seen_p: continue
            seen_p.add((key, proc))
            if name is None:
                add("process", f"{key} in {proc}", False, "not a plant sensor")
            else:
                true_p = SWAT_PROCESS_OF[SWAT_SENSOR_NAMES.index(name)]
                add("process", f"{name} in {proc}", true_p == proc,
                    "" if true_p == proc else f"{name} belongs to {true_p}")

    # 4. cross-process claims & 7. failure-mode claims (sentence level) ---
    for sent in _split_sentences(body):
        if NEG_CROSS_RE.search(sent):
            add("cross_process", "no cross-process coupling", ref["n_cross"] == 0,
                "" if ref["n_cross"] == 0 else f"evidence has {ref['n_cross']} cross-process edge(s)")
        elif POS_CROSS_RE.search(sent):
            pairs = []
            toks = [_resolve(t)[0] for t in TOKEN_RE.findall(sent.upper())]
            toks = [t for t in dict.fromkeys(toks) if t]
            for i in range(len(toks)):
                for j in range(i + 1, len(toks)):
                    k = frozenset((toks[i], toks[j]))
                    if k in ref["cross"]: pairs.append(k)
            ok = ref["n_cross"] >= 1 and (len(toks) < 2 or any(ref["cross"].get(k) for k in pairs))
            add("cross_process", "cross-process coupling asserted", ok,
                "" if ok else "no matching cross-process edge in evidence")
        if FAIL_RE.search(sent) and not NO_EVIDENCE_RE.search(sent):
            add("failure_mode", FAIL_RE.search(sent).group(0).lower(), False,
                "physical failure mode is not established by the subgraph evidence")

    # 5. classification claim --------------------------------------------
    c = classification.strip("[] ").lower()
    if c in ("structural", "contextual", "combined"):
        if c == "contextual": ok = ref["cross_ratio"] <= 0.4
        else: ok = ref["n_cross"] >= 1
        add("classification", c, ok, "" if ok else "classification inconsistent with cross-process edges in evidence")

    # 6. numeric claims ---------------------------------------------------
    seen_n = set()
    for m in NUM_RE.finditer(body):
        v = float(m.group(1))
        if v in seen_n: continue
        seen_n.add(v)
        ok = any(abs(v - x) <= 6e-4 for x in ref["numbers"])
        add("numeric", m.group(0).strip(), ok, "" if ok else "number not present in the evidence payload")

    n_total = len(claims); n_uns = sum(1 for c_ in claims if not c_["supported"])
    by_type = {}
    for c_ in claims:
        d = by_type.setdefault(c_["type"], {"total": 0, "unsupported": 0})
        d["total"] += 1; d["unsupported"] += (not c_["supported"])
    return {"parse_mode": mode, "claims": claims, "n_total": n_total, "n_unsupported": n_uns,
            "rate": (n_uns / n_total) if n_total else None, "by_type": by_type,
            "flags": [f"UNSUPPORTED {c_['type']} claim: {c_['claim']} — {c_['reason']}"
                      for c_ in claims if not c_["supported"]]}


def pooled_rate(reports):
    """Eq. 7 pooled over explanations: N_unsup / N_total."""
    tot = sum(r["n_total"] for r in reports); uns = sum(r["n_unsupported"] for r in reports)
    return {"hallucination_rate": round(uns / tot, 4) if tot else None,
            "n_unsupported_claims": int(uns), "n_total_claims": int(tot),
            "n_explanations": len(reports),
            "explanations_with_unsupported": int(sum(1 for r in reports if r["n_unsupported"] > 0)),
            "per_explanation_rate": [None if r["rate"] is None else round(r["rate"], 4) for r in reports],
            "json_parse_rate": round(sum(1 for r in reports if r["parse_mode"] == "json") / max(len(reports), 1), 4)}


def repair_instruction(report):
    lines = "\n".join(f"- {f}" for f in report["flags"])
    return ("Your previous answer contained claims that are NOT supported by the evidence JSON:\n"
            f"{lines}\n"
            "Rewrite your answer as ONE valid JSON object with the same keys. Remove or correct ONLY the "
            "unsupported claims. Mention only sensors, edges and numbers that appear in the evidence JSON. "
            "Do not name a physical failure mode; write \"insufficient evidence\" instead.")


def macro_sensor_rate(reports):
    """Macro-average over explanations of (unsupported sensor/node references / sensor references)."""
    rates = []
    for r in reports:
        d = r["by_type"].get("sensor")
        if d and d["total"]: rates.append(d["unsupported"] / d["total"])
    return round(sum(rates) / len(rates), 4) if rates else None
