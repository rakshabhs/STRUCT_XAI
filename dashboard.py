"""Analyst dashboard (paper contribution 3).  Run:  streamlit run dashboard.py -- --dir outputs
Shows each alert's evidence subgraph (Plotly) next to the verified Gemini explanation,
the raw-vs-verified answer and every flagged unsupported claim."""
import json, os, sys
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

d = "outputs"
if "--dir" in sys.argv: d = sys.argv[sys.argv.index("--dir") + 1]
st.set_page_config(page_title="StructXAI", layout="wide")
st.title("StructXAI — verified, graph-grounded anomaly explanations (SWaT)")
try:
    alerts = json.load(open(os.path.join(d, "alerts_swat.json"), encoding="utf-8"))
    results = json.load(open(os.path.join(d, "results_swat.json"), encoding="utf-8"))
except FileNotFoundError:
    st.error(f"Run main.py first; no results found in '{d}'."); st.stop()

st.sidebar.header("Run")
st.sidebar.write({"data": results["data_source"], "scoring": results["scoring_mode"],
                  "SL-GAD F1": results["SL-GAD"]["F1"], "ROC-AUC": results["SL-GAD"]["ROC-AUC"]})
i = st.sidebar.selectbox("Alert", range(len(alerts)),
                         format_func=lambda k: f"{k+1}. {alerts[k]['sensor']}  t={alerts[k]['window_start']}")
a = alerts[i]; p = a["payload"]
c1, c2 = st.columns([1, 1])
with c1:
    st.subheader(f"Evidence subgraph — target {a['sensor']}")
    G = nx.Graph()
    for n in p["nodes"]: G.add_node(n["sensor_name"], **n)
    for e in p["edges"]:
        G.add_edge(e["source"].split("(")[1][:-1], e["target"].split("(")[1][:-1], w=e["importance"], cross=e["cross_process"])
    pos = nx.spring_layout(G, seed=1)
    fig = go.Figure()
    for u, v, dd in G.edges(data=True):
        fig.add_trace(go.Scatter(x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]], mode="lines", hoverinfo="text",
                                 text=f"{u}-{v} importance={dd['w']}", showlegend=False,
                                 line=dict(width=1 + 6 * dd["w"], color="crimson" if dd["cross"] else "gray")))
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G], y=[pos[n][1] for n in G], mode="markers+text", text=list(G.nodes),
                             textposition="top center", showlegend=False,
                             marker=dict(size=[26 if G.nodes[n].get("is_target") else 16 for n in G],
                                         color=[G.nodes[n]["anomaly_score"] for n in G], colorscale="YlOrRd", showscale=True,
                                         colorbar=dict(title="node z"))))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), xaxis_visible=False, yaxis_visible=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red edges = cross-process. Fidelity: " + json.dumps(a["faithfulness"]))
with c2:
    models = list(a["llm"].keys())
    if not models: st.info("No LLM output in this run (no Gemini key).")
    for m in models:
        r = a["llm"][m]; st.subheader(f"Verified explanation — {m}")
        v = r["verification"]; vr = r["verification_raw"]
        st.write(f"Claims: {v['n_total']}  | unsupported before verification: {vr['n_unsupported']}  | after: {v['n_unsupported']}  | repairs: {r['repairs_used']}")
        try: st.json(json.loads(r["explanation"]))
        except Exception: st.text(r["explanation"])
        for fl in v["flags"]: st.warning(fl)
        with st.expander("Raw (pre-verification) answer & its flags"):
            st.text(r["explanation_raw"]); [st.error(f) for f in vr["flags"]]
