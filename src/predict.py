"""Step 7: one trial in, one probability out.

  python src/predict.py NCT02420821 NCT04368728   # look up specific trials
  python src/predict.py --top 20                  # highest forecasts for today's open Phase 3s

Two kinds of forecast, both made without knowing the outcome:
  test      Phase 3 trials started 2015-17. The model was trained and tuned only on
            trials started up to 2014, leaving out every trial of the same drug, so
            this is an out-of-sample forecast, shown next to what actually happened.
  pipeline  Running Phase 3 trials started 2018+ whose drug has no FDA approval yet and
            whose 8-year window is still open. The model was refit on every labelled
            trial (2005-2017). Shown: the chance at the trial's start, and the chance now
            (approval in the rest of the window, given none so far).
Other trials (training years, non-industry, no US site, vaccines, ...) are outside the
model's scope and get no forecast.
"""
from __future__ import annotations

import sys

import pandas as pd

from common import FEATURES_PARQUET, RESULTS_DIR


def load():
    F = pd.read_parquet(FEATURES_PARQUET, columns=["nct_id", "brief_title", "lead_sponsor",
                                                   "start_date", "focus_keys", "approval_date"])
    test = pd.read_csv(RESULTS_DIR / "test_predictions.csv")[["nct_id", "final_uncalibrated", "final_platt", "y"]] \
        .rename(columns={"final_uncalibrated": "probability"}).assign(kind="test")
    pipe = pd.read_csv(RESULTS_DIR / "pipeline_forecasts.csv") \
        .rename(columns={"probability_now": "probability"})[["nct_id", "probability", "probability_at_start"]] \
        .assign(kind="pipeline", y=float("nan"))
    return pd.concat([test, pipe]).merge(F, on="nct_id", how="left")


def show(r):
    print(f"{r.nct_id}  started {r.start_date:%Y}  {r.lead_sponsor}")
    print(f"    {r.brief_title}")
    print(f"    new drug(s): {', '.join(list(r.focus_keys)[:4])}")
    if r.kind == "test":
        # on the test years the Platt-calibrated score was over-confident (Brier worse than the
        # raw blend), so the raw blend is shown first; read both as rankings more than as odds
        outcome = f"approved {r.approval_date:%Y-%m}" if r.y == 1 else "not approved within 8 years"
        print(f"    score (raw blend) = {r.probability:.2f}, Platt-calibrated = {r.final_platt:.2f}   "
              f"[out-of-sample; actual: {outcome}]")
        return
    print(f"    P(approval in the rest of the 8 years) = {r.probability:.2f}", end="   ")
    print(f"[open question; at the trial's start it was {r.probability_at_start:.2f}]")


def main(args):
    P = load()
    if args[:1] == ["--top"]:
        n = int(args[1]) if len(args) > 1 else 20
        for r in P[P.kind == "pipeline"].sort_values("probability", ascending=False).head(n).itertuples():
            show(r)
        return
    for nct in args:
        hit = P[P.nct_id == nct.upper()]
        if hit.empty:
            print(f"{nct}: no forecast (outside the model's scope: see the docstring)")
        for r in hit.itertuples():
            show(r)


if __name__ == "__main__":
    main(sys.argv[1:] or ["--top", "10"])
