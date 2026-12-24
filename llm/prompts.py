"""Prompt templates.  Placeholders use {{double braces}} (filled with str.replace)."""

OUTPUT_SCHEMA = """{
  "physical_topology": "<2-4 sentences: which sensors are connected, their sub-processes, cross-process edges>",
  "anomaly_evidence":  "<2-4 sentences: why the target sensor is anomalous, citing edge importances / scores from the evidence>",
  "classification":    "Structural" | "Contextual" | "Combined" | "Insufficient evidence",
  "confidence":        "High" | "Medium" | "Low",
  "cited_sensors":     ["<exact sensor names, e.g. FIT101>"],
  "cited_edges":       ["<SOURCE->TARGET using exact sensor names>"]
}"""

# ── Constrained (StructXAI) prompt ─────────────────────────────────
SYSTEM_PROMPT_SWAT = """You are an industrial control system (ICS) anomaly explanation assistant.
The plant is SWaT (Secure Water Treatment): 6 stages P1 (raw water) .. P6 (backwash) with 51 sensors/actuators.
Naming: FIT=flow, LIT=level, P=pump, MV=motorised valve, AIT=analyser, DPIT/PIT=pressure, UV=UV unit.

STRICT RULES
1. Use ONLY the evidence JSON and edge list in the user message. Do not use outside assumptions.
2. Refer to sensors by their exact sensor name (e.g. FIT101). Never mention a sensor, edge, or number
   that does not appear in the evidence.
3. Cross-process edges (endpoints in different sub-processes) indicate a structural anomaly.
4. A high score on one sensor with no cross-process edges indicates a contextual anomaly.
5. Do NOT name a physical failure mode (pump fault, stuck valve, sensor drift, leak, attack ...).
   The evidence does not establish one; write "insufficient evidence" if asked about causes.
6. Output exactly ONE valid JSON object and nothing else."""

USER_TEMPLATE_SWAT = """Below is the GNN-extracted explanation subgraph S for the anomalous SWaT sensor.

=== EVIDENCE (structured subgraph JSON) ===
{{payload_json}}

=== EDGE LIST (sorted by GNNExplainer importance) ===
{{edge_list}}

=== TASK ===
Explain why sensor {{central_sensor}} (node {{central_node}}, score={{central_score}}) was flagged,
using ONLY the evidence above. Return ONE JSON object with exactly this schema:
{{schema}}"""

# ── Unconstrained baseline (no subgraph) ───────────────────────────
SYSTEM_PROMPT_UNCONSTRAINED = """You are an industrial control system (ICS) anomaly explanation assistant for the
SWaT (Secure Water Treatment) testbed: 6 stages P1 (raw water) .. P6 (backwash), 51 sensors/actuators
(FIT=flow, LIT=level, P=pump, MV=valve, AIT=analyser, DPIT/PIT=pressure, UV=UV unit).
Output exactly ONE valid JSON object and nothing else."""

USER_TEMPLATE_UNCONSTRAINED = """A graph neural network flagged sensor {{central_sensor}} (node {{central_node}}) of the
SWaT plant with anomaly score {{central_score}}. Explain which related sensors are involved and why it is anomalous.
Return ONE JSON object with exactly this schema:
{{schema}}"""

# ── Repair (verification feedback) ─────────────────────────────────
REPAIR_TEMPLATE = """{{original_user_message}}

=== VERIFICATION FEEDBACK ===
{{instruction}}"""
