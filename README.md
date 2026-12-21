# 4Stage-RAG

A hybrid retrieval-augmented question-answering system for Chinese baijiu
production knowledge. The system combines a wiki-style process knowledge base,
a structured production-data module, graph-based causal diagnosis, calibrated
abstention gates, and evidence-anchored answer generation.

This repository is the code and data release accompanying the manuscript. It
contains the system implementation, evaluation/judging utilities, four baseline
tier scripts, and aggregate results. All data included here are synthetic or
aggregate; no proprietary enterprise data are distributed.

## Web interface

![4Stage-RAG web interface](assets/webui.png)

The Streamlit demo UI (`app.py`) shows knowledge-base status in the sidebar and
provides source-cited baijiu process QA in the main panel. Run it with
`streamlit run app.py` after configuring the API keys.

## Knowledge-graph visualization

![Wiki page graph neighborhood](assets/wiki_graph.png)

Example neighborhood of a diagnostic page in the wiki-link knowledge graph:
nodes are wiki pages (diagnostic, concept, or process pages) and directed
edges represent page references (8 pages / 21 directed edges shown).

## Repository layout

```
4Stage-RAG/
├── app.py                     # Streamlit demo UI
├── assets/                    # README images (web interface screenshot)
├── config.example.yaml        # Sanitized configuration template (copy to config.yaml)
├── .env.example               # Environment variable template (copy to .env)
├── requirements.txt           # Core dependencies
├── requirements-lock.txt      # Full pip freeze snapshot of the dev environment
├── LICENSE                    # MIT license
├── src/                       # Core QA engine (17 modules)
├── prompts/                   # Fallback system-prompt branches (Jinja2)
├── tests/                     # Unit tests (offline; 157 tests)
├── eval/                      # Judges, statistics, ablations, analysis scripts
│   ├── baselines/             # Baseline tier construction / running / auditing
│   └── eval_retrieval.py      # Retrieval evaluation
├── examples/                  # Fully synthetic mini vault + data tables
└── results/                   # Aggregate results (main table + significance tests)
```

## Requirements

- Python >= 3.10 (tested on 3.14)
- Core dependencies: `pip install -r requirements.txt`
- Optional baseline-index dependencies (only needed to rebuild the baseline
  indexes): `faiss-cpu`, `llama-index`, `haystack-ai`, `lightrag-hku`, `pyarrow`
- For an exact snapshot of the development environment, see
  `requirements-lock.txt`.

## Setup

```bash
pip install -r requirements.txt
cp config.example.yaml config.yaml      # edit paths if using your own vault
cp .env.example .env                    # set DEEPSEEK_API_KEY / DASHSCOPE_API_KEY
```

The system calls external LLM and embedding APIs (DeepSeek and DashScope) with
the keys from `.env` / environment variables. Unit tests and the synthetic
example do not require network access.

## Quick start (synthetic examples)

All files under `examples/` are **synthetic** and contain no enterprise data.

```bash
python examples/build_example_db.py     # builds examples/baijiu_prod.db
pytest -q                               # 157 offline unit tests
streamlit run app.py                    # optional demo UI (needs API keys)
```

`config.example.yaml` points to the synthetic vault at `./examples/vault` and
the example SQLite database at `./examples/baijiu_prod.db`.

## Data module tables

The structured data module (`src/data_module.py`) builds seven SQLite tables:

| Table | Content |
|---|---|
| `kpi_monthly` | Monthly production KPIs |
| `anomaly_events` | Standardized anomaly event ledger |
| `flavor_data` | Flavor compound measurements |
| `std_thresholds` | Process-standard parameter ranges |
| `std_adjust_rules` | Corrective-action rules |
| `quality_check` | Quality inspection records |
| `ccp_responsibility` | Critical control point responsibility matrix |

Input CSV/JSON sources are configured under `data_module.sources` in
`config.yaml`; example inputs are under `examples/vault/00.raw/`.

## Results

`results/` contains aggregate results only (no question text, model answers, or
retrieved context):

- `main_table.json` / `main_table.csv` — main comparison table: frozen ours +
  four baseline tiers (BM25, Naive RAG, Advanced RAG, LightRAG) + non-RAG
  control (base_llm). Metrics: A parameter EM, A relevance (1–5), B data EM,
  C hit@1 / hit@3 (primary root-cause coverage), D correct rate, D
  hallucination exposure (n=70), D false refusal.
- `main_table_stats.json` — paired exact McNemar tests and BH-FDR adjusted
  q-values (`family_m = 18`).
- `m1s100_analysis.json` — model-sensitivity analysis on the 100-item subset
  (aggregate only).

Key evaluation scripts:

- `eval/score_em.py` — EM scorer (value/unit/interval normalization; precision-
  based matching for decimal expected values)
- `eval/judge_answers.py`, `eval/judge_relevance.py`, `eval/judge_c_cross.py`,
  `eval/judge_rel_cross.py`, `eval/classify_d_refusal.py`,
  `eval/citation_form_audit.py`, `eval/metrics_trust.py` — judging and analysis
  utilities
- `eval/sig_mcnemar.py`, `eval/make_main_table_stats.py`,
  `eval/power_analysis.py`, `eval/cluster_robust.py` — statistical analysis
- `eval/ablation_run.py`, `eval/ablation_coverage.py`,
  `eval/ablation_coverage_subsets.py`, `eval/strip_ablation.py`,
  `eval/sweep_reject_threshold.py`, `eval/sweep_sparse_weight.py` — ablations
  and parameter sweeps
- `eval/run_baselines.py` and `eval/baselines/` — baseline answering runners
  and tier index construction
- `eval/gen_A_from_kb.py` — A-class question-bank generation toolchain

For deterministic retrieval experiments set `PYTHONHASHSEED=0`: the synonym
expansion step in `src/retriever.py` iterates over a Python set, so cross-
process results otherwise depend on hash randomization.

Evaluation scripts that operate on per-item artifacts expect result files
under `eval/results/` (for example `main_bm25.json`, `main_llamaindex.json`,
`main_haystack.json`, `main_lightrag.json`). Those per-item files contain
model answers and are not included in this release; the aggregate statistics
computed from them are preserved in `results/`.

## Data availability

The production knowledge base, structured production records, and the
evaluation question set are proprietary to the cooperating enterprise and
cannot be publicly released. This repository ships:

1. the complete method and evaluation code;
2. a fully synthetic minimal dataset (`examples/`) that exercises the same
   schemas and interfaces;
3. aggregate results (`results/`).

Access to the full benchmark may be requested from the corresponding author,
subject to institutional and enterprise approval.

## License

Code is released under the MIT License (see `LICENSE`). This license does not
cover any enterprise data, which is not included in this repository.

## Citation

Please cite the accompanying manuscript. A `CITATION.cff` will be added when a
public release DOI is assigned.
