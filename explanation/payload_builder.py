"""Serialise the explanation subgraph S_i into the structured JSON evidence payload
(node identifiers, sensor states, relational edges) that is injected into the prompt."""
import numpy as np
from config import SWAT_PROCESS_OF


def build_llm_payload_v2_swat(explanation, node_scores_graph, node_idx, sensor_names,
                              top_edges=15, sensor_states=None):
    """
    explanation       : dict from StructXAIExplainerV2.explain_node (or an ablation mask dict)
    node_scores_graph : per-node anomaly scores of THIS snapshot (np.ndarray / tensor, [51]);
                        for the GNN detector these are node z-scores vs. normal training scores
    sensor_states     : optional {node_id: {"window_mean":..,"window_last":..,"z_vs_normal":..}}
    """
    node_scores_graph = np.asarray(node_scores_graph, dtype=np.float64)
    subgraph, node_subset = explanation["subgraph"], explanation["node_subset"]
    edge_mask, binary_mask = explanation["edge_mask"], explanation["binary_mask"]
    faith = explanation["faithfulness"]
    pm = SWAT_PROCESS_OF
    name = lambda i: sensor_names[i] if i < len(sensor_names) else f"S{i}"

    nodes_info = []
    for orig_i in node_subset:
        i = int(orig_i)
        d = {"id": f"N{i}", "sensor_name": name(i), "sub_process": pm.get(i, "?"),
             "anomaly_score": round(float(node_scores_graph[i]), 4),
             "is_target": bool(i == int(node_idx))}
        if sensor_states and i in sensor_states:
            d["state"] = sensor_states[i]
        nodes_info.append(d)

    sel_imp = edge_mask[binary_mask.bool()].tolist()
    sub_src, sub_dst = subgraph.edge_index[0].tolist(), subgraph.edge_index[1].tolist()
    edges_raw = []
    for j, (s, d) in enumerate(zip(sub_src, sub_dst)):
        if s < len(node_subset) and d < len(node_subset):
            imp = sel_imp[j] if j < len(sel_imp) else 0.0
            os_, od_ = int(node_subset[s]), int(node_subset[d])
            edges_raw.append({"source": f"N{os_} ({name(os_)})", "target": f"N{od_} ({name(od_)})",
                              "importance": round(float(imp), 4),
                              "same_process": bool(pm.get(os_, "?") == pm.get(od_, "?"))})
    edges_info = sorted(edges_raw, key=lambda e: -e["importance"])[:top_edges]

    deg = {}
    for e in edges_info:
        deg[e["source"]] = deg.get(e["source"], 0) + 1
        deg[e["target"]] = deg.get(e["target"], 0) + 1
    target_key = f"N{node_idx} ({name(int(node_idx))})"
    cross_proc = sum(1 for e in edges_info if not e["same_process"])
    anom_hint = "structural" if cross_proc > len(edges_info) * 0.4 else "contextual"

    score_val = float(node_scores_graph[node_idx])
    z_score = (score_val - float(node_scores_graph.mean())) / (float(node_scores_graph.std()) + 1e-8)
    edges_clean = [{"source": e["source"], "target": e["target"], "importance": e["importance"],
                    "cross_process": not e["same_process"]} for e in edges_info]

    return {
        "task": "ICS Sensor Anomaly Explanation", "dataset": "SWaT",
        "central_node": f"N{node_idx}", "sensor_name": name(int(node_idx)),
        "sub_process": pm.get(int(node_idx), "?"),
        "central_node_score": round(score_val, 4),
        "central_node_zscore": round(float(z_score), 2),
        "anomaly_type_hint": anom_hint,
        "nodes": nodes_info, "edges": edges_clean,
        "edge_list_text": "\n".join(
            f"  {e['source']} → {e['target']}  (importance={e['importance']}  "
            f"{'cross-process' if e['cross_process'] else 'same-process'})" for e in edges_clean),
        "num_nodes_in_subgraph": int(len(node_subset)),
        "num_edges_in_subgraph": int(len(edges_clean)),
        "cross_process_edges": int(cross_proc),
        "topology_analysis": {"target_node_degree": int(deg.get(target_key, 0)),
                              "cross_process_ratio": round(cross_proc / max(len(edges_clean), 1), 3),
                              "anomaly_hint": anom_hint},
        "faithfulness": {k: faith.get(k) for k in ("fidelity_plus", "fidelity_minus", "sparsity")},
    }
