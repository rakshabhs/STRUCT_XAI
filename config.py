"""Default settings and physical SWaT topology; values are preserved from the monolith."""
import os

SWAT_SENSOR_NAMES = [
    "FIT101","LIT101","MV101","P101","P102",          # P1: raw water
    "AIT201","AIT202","AIT203","FIT201","MV201",       # P2: chemical dosing
    "P201","P202","P203","P204","P205","P206",
    "DPIT301","FIT301","LIT301","MV301","MV302",       # P3: ultrafiltration
    "MV303","MV304","P301","P302",
    "AIT401","AIT402","FIT401","LIT401","P401",        # P4: de-chlorination
    "P402","P403","P404","UV401",
    "AIT501","AIT502","AIT503","AIT504","FIT501",      # P5: reverse osmosis
    "FIT502","FIT503","FIT504","P501","P502",
    "PIT501","PIT502","PIT503",
    "FIT601","P601","P602","P603",                     # P6: backwash
]
N_SENSORS = len(SWAT_SENSOR_NAMES)   # 51

# Edges: physical causal connections (P1→P2→P3→P4→P5→P6 flow)
# These are the ground-truth edges; GNNExplainer explanations are
# verifiable against this physical topology.
SWAT_PHYSICAL_EDGES = [
    # P1 internal
    (0,1),(1,2),(2,3),(3,4),
    # P1 → P2
    (0,5),(1,5),(1,9),
    # P2 internal
    (5,6),(6,7),(7,8),(8,9),(9,10),(10,11),(11,12),(12,13),(13,14),(14,15),
    # P2 → P3
    (8,16),(15,17),
    # P3 internal
    (16,17),(17,18),(18,19),(19,20),(20,21),(21,22),(22,23),(23,24),
    # P3 → P4
    (18,25),(24,26),
    # P4 internal
    (25,26),(26,27),(27,28),(28,29),(29,30),(30,31),(31,32),(32,33),
    # P4 → P5
    (27,34),(33,35),
    # P5 internal
    (34,35),(35,36),(36,37),(37,38),(38,39),(39,40),(40,41),(41,42),(42,43),(43,44),
    (44,45),(45,46),(46,47),
    # P5 → P6
    (38,48),(47,49),
    # P6 internal
    (48,49),(49,50),
]

DEFAULT_EPOCHS = 300
DEFAULT_THRESHOLD_QUANTILE = 0.995
DEFAULT_N_EXPLAIN = 5
DEFAULT_TOP_K = 15
DEFAULT_LLM_TRIALS = 10
DEFAULT_DEVICE = "cpu"

# ── Graph construction / snapshots (paper Sec. III-C) ──────────────
# E = physical plant-topology edges  U  {(i,j): |Pearson r_ij| > tau}  (train data)
# G_t = one graph snapshot per sliding window of DEFAULT_WINDOW seconds
DEFAULT_WINDOW           = 10      # window length (1 Hz samples)
DEFAULT_STRIDE           = 5       # window stride
DEFAULT_CORR_THRESHOLD   = 0.80    # tau in |r| > tau  (set >1 to disable correlation edges)
DEFAULT_MAX_TRAIN_WINDOWS= 20000   # train snapshots scored for node statistics/threshold
DEFAULT_BATCH_SNAPSHOTS  = 32      # snapshots per training mini-batch
DEFAULT_STEPS_PER_EPOCH  = 20      # mini-batches per "epoch"
DEFAULT_NODE_AGG_TOPK    = 3       # window score = mean of top-k node z-scores
DEFAULT_SCORING          = "gnn"   # "gnn" (paper) | "legacy_fusion" (old statistical fusion)

# ── Explainer / subgraph extraction (paper Sec. III-E) ─────────────
DEFAULT_EXPLAINER_EPOCHS = 150
DEFAULT_EXPLAIN_HOPS     = 2       # = number of GNN layers
DEFAULT_ALERT_MIN_GAP    = 500     # min. timesteps between two explained alerts

# ── Verification layer ─────────────────────────────────────────────
DEFAULT_VERIFY_MAX_REPAIRS = 1

# Sub-process blocks (node index ranges), single source of truth
SWAT_PROCESS_BLOCKS = [(0,5,"P1"),(5,16,"P2"),(16,25,"P3"),
                       (25,34,"P4"),(34,48,"P5"),(48,51,"P6")]
SWAT_PROCESS_OF = {n: name for s_, e_, name in SWAT_PROCESS_BLOCKS for n in range(s_, e_)}

# ── LLM provider (live hallucination experiment) ───────────────────
# Switched from Anthropic to Gemini. Overridable via --gemini_model / the
# GEMINI_MODEL env var so the model string only lives in one place.
DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL  = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

# Temperature 0 for reproducibility (the reviewer's repeated-trials request
# is precisely because temp=0 is not a determinism guarantee on its own).
# Recorded here so it is defined once and can be logged with results.
DEFAULT_GEMINI_TEMPERATURE = 0

# Retries for transient Gemini errors (429/500/502/503/504, timeouts).
# Auth (401/403) and invalid-model (404) errors are never retried.
DEFAULT_GEMINI_MAX_RETRIES = 7

# Ground-truth anomaly-sensor extraction (hallucination experiment).
# z-score threshold (relative to TRAIN mean/std) used to decide whether a
# sensor's reading during a REAL (y_test==1) attack window counts as
# genuinely-anomalous ground truth. See detection/anomaly_scoring.py,
# get_ground_truth_anomaly_sensors().
DEFAULT_GT_Z_THRESH = 3.0
