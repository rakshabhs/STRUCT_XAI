# What the CURRENT paper (main.tex) says vs what this code does

## Which dataset?  The paper contradicts itself
| Where | Says |
|---|---|
| Abstract, Intro (why SWaT) | "synthetically generated SWaT-like dataset", 11 attack cases |
| Sec. III-B "Dataset Description", Table I title, Conclusion | real iTrust SWaT: 11 days, 496,800 normal + 449,919 attack records, 36 attacks |
| Sample payload caption | "values from the code's synthetic test mode" |
The code uses REAL SWaT only if you pass `--normal_csv` and `--swat_csv`; otherwise it silently generates synthetic data (50,000 train / 20,000 test steps, ~11% anomalies, 10 events). `results_swat.json -> data_source` tells which one was used. A run without both CSVs is synthetic. Paper must state ONE dataset everywhere.

## Claim-by-claim (this code = the zip you just got)
| Paper claim | This code | Match? |
|---|---|---|
| Fixed edges, NO correlation threshold; 9 features (mean,std,min,max,last,trend + 3 degree-based); ONE graph for the whole normal period, features recomputed over the alarm window | edges = physical ∪ {|r|>0.8}; per-window snapshots (10 s, stride 5); features = 6 window stats + degree, weighted degree, stage index; detector trained on snapshots | NO (use `--corr_threshold 2` to remove correlation edges; snapshots stay) |
| SL-GAD: 2 GAT layers, 4x32 heads, 1x32, ELU, dropout 0.3, mask 0.2, tau 0.5, Adam 5e-4, wd 1e-5, <=300 epochs, warm-up+cosine, clip 1.0, patience 50, score = 0.4 recon + 0.6 contrast; DOMINANT 2 GCN 128/32 | identical hyper-parameters | YES |
| (not in paper) how a timestep score is made | node z-score vs normal -> mean of top-3 -> max over windows; threshold = 99.5th pct of normal scores | add to paper |
| Explain the five highest-scoring sensors | explains the top-N alert windows (N = `--n_explain`, default 5), target = highest-z sensor of the window | partly |
| Mask objective has no gradient (stated as limitation); restart chosen by largest absolute change when only S kept | gradient-connected mask (PyG message masking), 2-hop candidates, restart chosen by Fid+; max 15 directed edges | NO (code is fixed; delete the limitation sentence) |
| Verification only flags, never rewrites; (b) and (c) equal by design; claim supported if it names >=1 sensor and all named sensors/edges are in S_i | 7 claim types (sensor, edge, sub-process, cross-process, classification, numeric, failure-mode); default = ONE repair call, so (c) < (b). `--max_repairs 0` = flags only | NO by default |
| Ablation (a) "TO BE MEASURED" | `--ablation` measures U, B, A, C, D | YES (needs live Gemini) |
| Abstract: macro unsupported sensor/node-reference rate 12.88% -> 1.82% (85.87% relative), 11 attack cases, Gemini "3.8 Flash", medium reasoning | `ablation.reduction.sensor_ref_macro` gives U, B, A and the relative reduction; use `--n_explain 11 --thinking_level medium --gemini_models <your model>` | reproducible only by running it; values will differ |
| Table I / Conclusion: StructXAI (ChatGPT-3.5 / ChatGPT-4o) 95.0 / 54.9 / 69.6 / 0.8341 / 96.0 / Fid+ 0.087 / Halluc 0.2143 | no ChatGPT anywhere (Gemini only); detection metrics do not depend on the LLM, so two rows are meaningless; Fid+ is defined differently | NO — values must be replaced by your run |
| eTaR = mean over attacks of (d_k + d_k c_k)/2 (Hwang et al.) | code computes event overlap: detected events / events (any 1 overlapping timestamp) | NO — rename "Event-F1 (overlap)" or compute official eTaPR from `predictions_swat.npz` |
| Fid+ = drop in "anomaly class probability" | Fid+ = (s(G) - s(G\S))/s(G), relative drop of the node's raw anomaly score (unsupervised GNN has no class probability) | change wording; value differs from 0.087 |
| Elasticsearch, Docker, Streamlit/Plotly | Streamlit/Plotly dashboard + Dockerfile exist; NO Elasticsearch | remove Elasticsearch |
| Hardware/versions, 0.67 s explanation, 1519 ms LLM | `computational_overhead` in results_swat.json measures the same quantities (LLM time includes verification/repair) | re-measure |

## What the ORIGINAL code printed on synthetic data (my machine, seed 42, default settings)
Pre 91.3 / Rec 54.2 / F1 68.0 / ROC-AUC 0.854 / event-F1 ~65.9 / Fid+ 0.47.
The paper's Table I (95.0 / 54.9 / 69.6 / 0.8341 / 96.0 / 0.087) is NOT reproduced exactly by it: only recall is close.
My legacy_fusion mode with correlation edges (tau=0.8) on synthetic data gave Pre 95.0 / Rec 55.6 / AUC 0.834 / Event-F1 96.0,
i.e. the paper numbers look like a SYNTHETIC-data run of some configuration. Check which run produced them.

## 503 "high demand" fix (this zip)
Retries each call up to 7 times with exponential backoff (3 s .. 60 s + jitter), then tries `--fallback_models`
(default gemini-2.5-flash, gemini-2.5-flash-lite; `--fallback_models ""` disables), caches every good answer in
`outputs/llm_cache` so re-running the SAME command resumes, and never raises: a failed call is reported, the run
finishes and saves results. If a fallback model answered, `results_swat.json -> llm_runtime` says so and you must
not report it as a single-model result. A server outage lasting longer than all retries cannot be prevented by code.
