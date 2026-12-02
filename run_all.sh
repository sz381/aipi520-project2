#!/usr/bin/env bash
# Rebuild everything. Run from the repository root.
# Needs data/raw (ClinicalTrials.gov XML) and data/fda/extracted (Drugs@FDA); see README.md.
set -euo pipefail
PY=${PY:-.venv/bin/python}
$PY src/parse_trials.py    # ~1 min   XML -> data/trials.parquet
$PY -I src/fda.py          # ~5 s     Drugs@FDA -> first approval date per drug
$PY -I src/cohort.py       # ~30 s    Phase 3 trials, new drugs, FDA labels
$PY src/features.py        # ~40 s    time-safe features
$PY src/train.py           # ~5 min   models, checks, pipeline forecasts
$PY src/figures.py         # ~10 s    results/fig1-8
