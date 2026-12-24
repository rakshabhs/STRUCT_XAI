# StructXAI (paper-aligned code, Gemini backend)

## Install
```
pip install -r requirements.txt
set GEMINI_API_KEY=your_key        # PowerShell: $env:GEMINI_API_KEY="your_key"   (Linux/mac: export ...)
python test_gemini.py              # checks key + model name
```
## Run
Smoke test (synthetic data, no API): `python main.py --fast --llm_provider mock`
**Real run (what goes into the paper):**
```
python main.py --normal_csv SWaT_Normal.csv --swat_csv SWaT_Attack.csv --ablation --n_explain 11 --llm_trials 3 --gemini_models YOUR_MODEL --thinking_level medium --out_dir outputs
```
(YOUR_MODEL = a model name your key can use, e.g. the one in test_gemini.py. If Gemini returns 503, the code retries, falls back and caches; just re-run the same command.)
Dashboard: `streamlit run dashboard.py -- --dir outputs`   (Docker: `docker build -t structxai . && docker run -p 8501:8501 structxai`)

Outputs in `outputs/`: results_swat.json, alerts_swat.json, predictions_swat.npz, PNG plots.
The final console block "VALUES TO PUT IN THE PAPER" lists every number measured in the run.

## Rules
* Numbers are reportable only if: real SWaT csv (not synthetic), live Gemini (not `--llm_provider mock`), `--ablation` on.
* `--scoring gnn` (default) = paper's GNN detector. `--scoring legacy_fusion` = old statistical fusion (GNN weight 10%); do NOT describe it as GNN detection.
* `--no_verify` disables the verification layer (for experiments only).
* Unit test of the verifier: `python tests/test_verifier.py`
* `structxai_ablation_corrected.py` and `check_indent.py` are old, unused snapshots.
