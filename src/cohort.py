"""Step 3: every Phase 3 drug trial, its new ("focus") drugs, and the FDA label.

Prediction time. A forecast is made when the trial is first publicly visible: the
later of its start date and its registration date (44% of trials are registered
after they start, 4% more than a month after). Everything below is "as of" that day.

Focus drugs. A Phase 3 often combines the new drug with approved ones
("drug X + docetaxel"). A drug in the trial is *background* if, at prediction time,
it was already FDA-approved, already in a Phase 4 (post-marketing)
trial, or already in 10+ earlier Phase 3 trials (common drugs whose FDA names
we may not match, e.g. old chemotherapies). The remaining drugs are the focus
drugs: the ones whose approval is still open. Earlier trials count only if they were
already publicly registered before the prediction time. A trial whose drug was
approved between its start and its registration has no open question and drops out. A drug is one intervention entry
(its name plus the other names listed with it, e.g. "GDC-0199, a.k.a. RO5537382"),
each name expanded by one synonym hop (MK-3475 = pembrolizumab = Keytruda). Rare
code-name collisions (AT1001 was used for two different drugs) can still mark a new
drug as approved; the trial is then left out rather than mislabelled as open.

Label. y = 1 if any focus drug got its FIRST FDA approval within 8 years of the
trial's start (Drugs@FDA, NDA/BLA only).

Sets.
  labelled  industry lead sponsor, at least one US site, started 2005-2017,
            Completed or Terminated, not a vaccine / blood / cell / gene product
            (CBER products are not in Drugs@FDA), purpose not diagnostic etc.
  status_check  same as labelled but with another final status (unknown, active,
            suspended...): its 8-year label is also fully observed. Used only for a
            sensitivity check of the Completed / Terminated restriction.
  scoring   same filters but started 2018-2026, not withdrawn, and the focus
            drug has no FDA approval yet: today's open questions.
All Phase 3 drug trials with a focus drug are kept (every sponsor, every
country), because the sponsor / condition track-record features need them.

Run:  python -I src/cohort.py
Out:  data/phase3_trials.parquet
"""
from __future__ import annotations

import bisect
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from common import (LABELLED_START_YEARS, PHASE3_PARQUET, SCORING_START_YEARS, WINDOW_YEARS)
from drugs import build_keys, load_trials
from fda import load_first_approval

ESTABLISHED_MIN_P3 = 10
EXCLUDED_PURPOSES = {"Diagnostic", "Basic Science", "Screening", "Health Services Research",
                     "Device Feasibility"}
# Products regulated by CBER are missing from Drugs@FDA, so their label would always be 0.
CBER_RE = re.compile(r"vaccin|gene therap|cell therap|car[- ]?t\b|chimeric antigen|stem cell|"
                     r"autologous|allogeneic|immune globulin|immunoglobulin|\bivig\b|albumin|"
                     r"factor viii|factor ix|fibrinogen|antithrombin|plasma", re.I)


def sorted_dates_by_key(df, raw_keys, phases):
    d = collections.defaultdict(list)
    for i in np.flatnonzero(df["phase"].isin(phases).to_numpy()):
        for k in raw_keys[i]:
            d[k].append(df.at[i, "pub"])  # only trials public before t count
    return {k: sorted(v) for k, v in d.items()}


def main():
    cols = ["nct_id", "phase", "start_date", "first_submitted", "interventions_json",
            "intervention_mesh", "conditions", "condition_mesh", "brief_title", "official_title",
            "lead_sponsor", "lead_sponsor_class", "countries", "overall_status", "primary_purpose"]
    df = load_trials(cols)
    ivkeys, raw_keys, cond_keys, syn = build_keys(df)
    first = load_first_approval()
    p3_dates = sorted_dates_by_key(df, raw_keys, {"Phase 3", "Phase 2/Phase 3"})
    p4_dates = sorted_dates_by_key(df, raw_keys, {"Phase 4"})
    window = pd.Timedelta(days=round(365.25 * WINDOW_YEARS))

    def n_before(dates, key, t):
        return bisect.bisect_left(dates.get(key, []), t)

    rows = []
    for i in np.flatnonzero((df["phase"] == "Phase 3").to_numpy()):
        if not ivkeys[i]:
            continue  # no Drug / Biological intervention
        t, t_pred = df.at[i, "t"], df.at[i, "pub"]   # start; prediction time (start or registration)
        # one group per intervention entry: its name + other names are ONE drug
        # ("GDC-0199, a.k.a. RO5537382" -> venetoclax), each name expanded one synonym hop;
        # MeSH terms not covered by an entry form their own groups
        groups = [set().union(*({k} | syn.get(k, set()) for k in keys)) for keys in ivkeys[i]]
        covered = set().union(*groups)
        groups += [{k} | syn.get(k, set()) for k in sorted(raw_keys[i] - covered)]
        focus, n_groups, n_background = set(), 0, 0
        for g in groups:
            n_groups += 1
            approved_before = any(x in first and first[x] < t_pred for x in g)
            established = max(n_before(p3_dates, x, t_pred) for x in g) >= ESTABLISHED_MIN_P3
            marketed = any(n_before(p4_dates, x, t_pred) > 0 for x in g)
            if approved_before or established or marketed:
                n_background += 1
            else:
                focus |= g
        if not focus:
            continue  # only already-approved / common drugs: not a first-approval question
        approval = min((first[x] for x in focus if x in first), default=pd.NaT)
        rows.append({"nct_id": df.at[i, "nct_id"], "focus_keys": sorted(focus)[:20],
                     "n_drug_groups": n_groups, "n_background_drugs": n_background,
                     "approval_date": approval,
                     "y": int(pd.notna(approval) and approval <= t + window)})
    P = pd.DataFrame(rows).merge(df.drop(columns=["interventions_json", "intervention_mesh"]),
                                 on="nct_id")

    year = P["t"].dt.year
    text = (P["brief_title"].fillna("") + " " + P["official_title"].fillna("") + " "
            + P["focus_keys"].map(" ".join))
    common_filter = ((P["lead_sponsor_class"] == "Industry")
                     & P["countries"].map(lambda c: "United States" in list(c))
                     & ~text.str.contains(CBER_RE)
                     & ~P["primary_purpose"].isin(EXCLUDED_PURPOSES))
    P["in_labelled"] = (common_filter & year.between(*LABELLED_START_YEARS)
                        & P["overall_status"].isin(["Completed", "Terminated"]))
    P["in_status_check"] = (common_filter & year.between(*LABELLED_START_YEARS)
                            & ~P["overall_status"].isin(["Completed", "Terminated", "Withdrawn"]))
    P["in_scoring"] = (common_filter & year.between(*SCORING_START_YEARS)
                       & (P["overall_status"] != "Withdrawn") & P["approval_date"].isna())
    P = P.drop(columns=["countries", "official_title"])
    P.to_parquet(PHASE3_PARQUET, index=False)

    L = P[P.in_labelled]
    print(f"Phase 3 drug trials with a focus drug: {len(P):,}")
    print(f"labelled set: {len(L):,} trials, {L.y.mean():.1%} approved within {WINDOW_YEARS} yr")
    print(L.groupby("overall_status").y.agg(["mean", "size"]).round(3).to_string())
    print(f"status-check set (other final statuses): {P.in_status_check.sum():,} trials, "
          f"{P[P.in_status_check].y.mean():.1%} approved")
    print(f"scoring set (started {SCORING_START_YEARS[0]}+, not approved yet): {P.in_scoring.sum():,} trials")
    for name in ["secukinumab", "semaglutide", "vericiguat", "naldemedine", "upadacitinib",
                 "evacetrapib", "solanezumab", "bitopertin"]:
        m = L[L.focus_keys.map(lambda ks: name in ks)]
        if len(m):
            print(f"  check {name:12s} {len(m):3d} trials, label {m.y.mean():.2f}, "
                  f"first approval {m.approval_date.min().date() if m.approval_date.notna().any() else '-'}")


if __name__ == "__main__":
    main()
