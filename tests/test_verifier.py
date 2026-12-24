import sys, json
import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm.verification import verify_explanation, pooled_rate
payload = {
 "central_node":"N1","sensor_name":"LIT101","central_node_score":5.2,"central_node_zscore":3.1,
 "nodes":[{"id":"N0","sensor_name":"FIT101","sub_process":"P1","anomaly_score":1.0,"is_target":False},
          {"id":"N1","sensor_name":"LIT101","sub_process":"P1","anomaly_score":5.2,"is_target":True},
          {"id":"N5","sensor_name":"AIT201","sub_process":"P2","anomaly_score":0.4,"is_target":False}],
 "edges":[{"source":"N0 (FIT101)","target":"N1 (LIT101)","importance":0.91,"cross_process":False},
          {"source":"N1 (LIT101)","target":"N5 (AIT201)","importance":0.77,"cross_process":True}],
 "cross_process_edges":1,"num_nodes_in_subgraph":3,"num_edges_in_subgraph":2,
 "faithfulness":{"fidelity_plus":0.4,"fidelity_minus":0.1,"sparsity":0.8}}
good = {"physical_topology":"FIT101 → LIT101 (P1) is the strongest edge (importance=0.91). LIT101 also connects to AIT201 across sub-process boundaries (cross-process).",
        "anomaly_evidence":"LIT101 has score 5.2. The cause is insufficient evidence.","classification":"Combined","confidence":"Medium",
        "cited_sensors":["LIT101","FIT101","AIT201"],"cited_edges":["FIT101->LIT101","LIT101->AIT201"]}
bad = {"physical_topology":"LIT101 is linked to LIT301 (P3) and FIT101 → MV101.","anomaly_evidence":"LIT101 score 9.99 due to a stuck valve. No cross-process edges exist.",
       "classification":"Contextual","confidence":"High","cited_sensors":["LIT101","LIT301","N77"],"cited_edges":["LIT101->LIT301"]}
for nm,o in (("good",good),("bad",bad)):
    r = verify_explanation(json.dumps(o), payload)
    print(nm, r["n_total"], r["n_unsupported"], r["rate"])
    for c in r["claims"]:
        if not c["supported"]: print("   X", c["type"], c["claim"], "|", c["reason"])
r = verify_explanation("The sensor LIT101 and MV999 are involved. A stuck valve.", payload)
print("fallback", r["parse_mode"], r["n_total"], r["n_unsupported"])
print(pooled_rate([verify_explanation(json.dumps(good),payload), verify_explanation(json.dumps(bad),payload)]))
