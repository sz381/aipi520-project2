"""Drug and condition keys, and drug synonyms, shared by cohort.py and features.py.

Drug synonyms (code name <-> INN <-> brand, e.g. MK-3475 = pembrolizumab =
Keytruda) are learned from interventions that list `other_name`s. A pair is
kept only if it appears together in at least 2 trials and accounts for >= 30%
of the rarer name's appearances, and synonyms are expanded ONE hop only: a full
transitive closure chains combination regimens into one giant "drug".
"""
from __future__ import annotations

import collections
import itertools
import json

import pandas as pd

from common import TRIALS_PARQUET, normalize_condition, normalize_drug

# MeSH intervention terms that are drug *classes*, not drugs.
_CLASS_WORDS = ("agents", "inhibitors", "antibodies", "vaccines", "drugs", "combinations",
                "hormones", "antagonists", "agonists", "products", "preparations",
                "compounds", "analogs", "derivatives", "blockers", "modulators")
# Condition keys too broad to say "same indication".
GENERIC_CONDITIONS = {
    "neoplasms", "neoplasm", "cancer", "cancers", "tumor", "tumors", "tumour", "carcinoma",
    "adenocarcinoma", "solid tumor", "solid tumors", "solid tumour", "advanced solid tumors",
    "advanced solid tumor", "malignant solid tumor", "neoplasm metastasis", "metastatic cancer",
    "recurrence", "agnosia", "syndrome", "disease", "diseases", "infection", "infections",
    "inflammation", "healthy", "healthy volunteers", "healthy volunteer", "healthy subjects",
    "chronic disease", "disease progression", "pathologic processes", "critical illness",
    "neoplasms by site", "neoplasms second primary", "lymphoma", "leukemia", "pain",
}


def drug_keys_by_intervention(interventions_json):
    """List of key-sets, one per Drug/Biological intervention."""
    out = []
    for iv in json.loads(interventions_json):
        if iv.get("type") not in ("Drug", "Biological"):
            continue
        keys = {k for k in [normalize_drug(iv.get("name"))] +
                [normalize_drug(o) for o in iv.get("other_names", [])] if k}
        if keys:
            out.append(keys)
    return out


def mesh_drug_keys(mesh_terms):
    keys = set()
    for m in mesh_terms:
        if any(w in m.lower() for w in _CLASS_WORDS):
            continue
        k = normalize_drug(m)
        if k:
            keys.add(k)
    return keys


def condition_keys(conditions, mesh):
    keys = {normalize_condition(x) for x in list(conditions) + list(mesh)}
    return {k for k in keys if k and k not in GENERIC_CONDITIONS}


def learn_synonyms(per_trial_ivkeys):
    """One-hop synonym map from name / other_name co-listing."""
    freq, pair = collections.Counter(), collections.Counter()
    for ivkeys in per_trial_ivkeys:
        seen_keys, seen_pairs = set(), set()
        for keys in ivkeys:
            seen_keys |= keys
            ks = sorted(k for k in keys if len(k) >= 5)
            if 2 <= len(ks) <= 4:
                seen_pairs |= set(itertools.combinations(ks, 2))
        freq.update(seen_keys)
        pair.update(seen_pairs)
    syn = collections.defaultdict(set)
    for (a, b), w in pair.items():
        if w >= 2 and w / min(freq[a], freq[b]) >= 0.3:
            syn[a].add(b)
            syn[b].add(a)
    return syn


def load_trials(columns=None):
    """All interventional trials with a usable start time `t` (start date, else registration)
    and `pub`, the first day the trial had both started and been publicly registered.
    History features count a trial only from `pub` on: some sponsors register trials
    years after they start, and such records were not visible at the time."""
    df = pd.read_parquet(TRIALS_PARQUET, columns=columns)
    df["t"] = df["start_date"].fillna(df["first_submitted"])
    df["pub"] = df[["t", "first_submitted"]].max(axis=1)
    return df[df["t"].notna()].reset_index(drop=True)


def build_keys(df):
    """Per-trial drug key-sets, raw drug keys, condition keys, and the synonym map."""
    ivkeys = df["interventions_json"].map(drug_keys_by_intervention)
    syn = learn_synonyms(ivkeys)
    raw_keys = [set().union(*iv) | mesh_drug_keys(m) if iv else set()
                for iv, m in zip(ivkeys, df["intervention_mesh"])]
    cond_keys = [condition_keys(c, m) for c, m in zip(df["conditions"], df["condition_mesh"])]
    return ivkeys, raw_keys, cond_keys, syn
