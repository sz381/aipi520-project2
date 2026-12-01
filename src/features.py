"""Step 4: features for every labelled and scoring trial.

Prediction time = the later of the trial's start and its registration (the first day
it is publicly visible). Every history feature uses only what was public by then:
history counts only look at trials that had started AND been publicly registered
earlier (about 15% of earlier trials were registered only after a later trial had
started), and the sponsor / condition track records only count earlier Phase 3s
(public >= 3 years before) whose FDA approval had already happened by then.

Column prefixes are the feature groups (used for ablation):
  design__  sponsor__  geo__  disease__  drug__  elig__  time__
`text` is the free text for the TF-IDF model, with the trial's own drug names removed
(records are often edited after approval to add the brand name, which would leak the
outcome, and a drug's name would let the model recognise the drug across trials). `leak_enrollment` (actual enrollment, known only after the trial) is kept for
the leakage check and is never a feature.

Not a feature on purpose: the number of drug *names* in the trial. Approved drugs gain
brand names in their records, so counting names would leak the label.

Run:  python src/features.py
Out:  data/features.parquet
"""
from __future__ import annotations

import bisect
import collections
import json
import re

import numpy as np
import pandas as pd

from common import FEATURES_PARQUET, PHASE3_PARQUET, norm_sponsor, normalize_drug
from drugs import build_keys, load_trials

EUROPE = {"Germany", "France", "United Kingdom", "Spain", "Italy", "Poland", "Belgium",
          "Netherlands", "Czechia", "Denmark", "Hungary", "Russia", "Sweden", "Austria",
          "Switzerland", "Bulgaria", "Greece", "Romania", "Norway", "Ukraine", "Finland",
          "Slovakia", "Portugal", "Serbia", "Ireland", "Croatia", "Lithuania", "Latvia",
          "Estonia", "Slovenia", "Belarus", "Georgia", "Moldova", "Iceland", "Luxembourg"}
EAST_ASIA = {"China", "South Korea", "Japan", "Taiwan", "Hong Kong", "Singapore"}

AREAS = {  # therapeutic area -> regex over condition text + condition MeSH
    "oncology": r"cancer|neoplas|tumou?r|carcinom|lymphom|leukemi|leukaemi|myelom|melanom|sarcom|"
                r"glioblastom|gliom|blastom|metasta|myelodysplas|malignan|mesotheliom",
    "cardiovascular": r"heart|cardi|hypertens|coronary|atrial|arrhythm|thromb|stroke|vascular|"
                      r"angina|myocard|embolism|atheroscl",
    "metabolic": r"diabet|obes|lipid|cholesterol|triglycer|metabolic|insulin|glycem|gout|uric",
    "infectious": r"infect|hiv|hepatitis|influenza|virus|viral|bacter|sepsis|tubercul|malaria|"
                  r"covid|sars|fung|pneumonia|herpes|cytomegalo|papilloma",
    "neurology": r"alzheimer|parkinson|epilep|seizure|sclerosis|migraine|neuropath|dementia|"
                 r"huntington|amyotroph|neuralgia|spinal muscular|dystroph",
    "psychiatry": r"schizophren|depress|bipolar|anxiety|adhd|attention deficit|autis|"
                  r"psychos|substance|alcohol|opioid|insomnia|ptsd|stress disorder",
    "respiratory": r"asthma|copd|pulmonary disease|cystic fibrosis|bronch|idiopathic pulmonary|"
                   r"respiratory",
    "immunology": r"rheumatoid|psoria|lupus|crohn|colitis|inflammatory bowel|spondyl|"
                  r"atopic|dermatitis|urticaria|sjogren|vasculitis|arthritis",
    "ophthalmology": r"eye|macular|retin|glaucoma|uveitis|ocular|conjunctiv|keratit",
    "gi_hepatic": r"liver|hepat|cirrhos|steatohep|nash|biliary|pancreatit|gastro|bowel syndrome|"
                  r"constipation|reflux",
    "renal_uro": r"kidney|renal|nephr|bladder|urinar|incontinence|prostat",
    "pain": r"\bpain|analges|anesthe|anaesthe",
}
OUTCOME_FLAGS = {
    "safety": r"safety|adverse|tolerab|toxicit",
    "hard_efficacy": r"surviv|mortality|death|response rate|objective response|remission|relapse|"
                     r"progression|exacerbation|event",
    "change_from_baseline": r"change from baseline|change in",
    "biomarker": r"biomarker|level|concentration|viral load|hba1c|ldl",
}
PHASE_GROUP = {"Phase 1": "p1", "Early Phase 1": "p1", "Phase 1/Phase 2": "p1", "Phase 2": "p2",
               "Phase 2/Phase 3": "p3", "Phase 3": "p3", "Phase 4": "p4"}
TWO_YEARS, THREE_YEARS = pd.Timedelta(days=730), pd.Timedelta(days=1095)


def _s(x):
    """str or '' (pandas gives NaN floats for missing strings)."""
    return x if isinstance(x, str) else ""


def _num(x, default=np.nan):
    return default if x is None or (isinstance(x, float) and np.isnan(x)) else x


def _norm(w):
    return re.sub(r"[^a-z0-9]+", "", w.lower())


def drug_name_words(ivs):
    """Every word (>= 4 characters) of the trial's drug intervention names and other names:
    'Kovacaine Mist' -> {kovacaine}, 'ISIS 304801' -> {isis, 304801}."""
    words = set()
    for iv in ivs:
        if iv.get("type") not in ("Drug", "Biological"):
            continue
        for name in [_s(iv.get("name"))] + [_s(o) for o in iv.get("other_names", [])]:
            # skip dose / form / placebo words ('tablets', 'placebo'): normalize_drug drops them
            words |= {_norm(w) for w in re.split(r"[\s/,;()\[\]+]+", name)
                      if len(_norm(w)) >= 4 and normalize_drug(w)}
    return words


def strip_drug_names(text, keys, name_words=()):
    """Remove the trial's drug names from free text: single words that are a drug key or a
    word of a drug name, and 2-3 word runs that together form a key ('ISIS 304801',
    'trastuzumab deruxtecan'). Words are split on '/' too ('MK-3475/pembrolizumab')."""
    keys, name_words = set(keys), set(name_words)
    toks = [w for w in re.split(r"[\s/]+", text) if w]
    norm = [_norm(w) for w in toks]
    drop = [n in keys or n in name_words for n in norm]
    for size in (2, 3):
        for i in range(len(toks) - size + 1):
            if "".join(norm[i:i + size]) in keys:
                drop[i:i + size] = [True] * size
    return " ".join(w for w, d in zip(toks, drop) if not d)


def count_items(text):
    """Rough count of bullet items in the inclusion / exclusion sections."""
    if not text:
        return np.nan, np.nan
    parts = re.split(r"exclusion criteria", text, maxsplit=1, flags=re.I)
    bullet = re.compile(r"^\s*(?:[-*•·]|\d+[.)])\s+", re.M)
    return len(bullet.findall(parts[0])), (len(bullet.findall(parts[1])) if len(parts) > 1 else 0)


class History:
    """Sorted start dates per key -> 'how many started before t'."""

    def __init__(self):
        self.d = collections.defaultdict(list)

    def add(self, key, t):
        self.d[key].append(t)

    def freeze(self):
        for k in self.d:
            self.d[k].sort()

    def before(self, key, t):
        return bisect.bisect_left(self.d.get(key, ()), t)

    def max_before(self, keys, t):
        return max((self.before(k, t) for k in keys), default=0)

    def max_window(self, keys, t, width):
        return max((self.before(k, t) - self.before(k, t - width) for k in keys), default=0)


class TrackRecord:
    """Earlier Phase 3s per key (sponsor or condition): how many had started >= 3 years
    before t, and how many of those had their FDA approval before t."""

    def __init__(self):
        self.pairs = collections.defaultdict(list)

    def add(self, key, start, approval):
        self.pairs[key].append((start, approval))

    def freeze(self):
        self.starts, self.approvals = {}, {}
        for k, v in self.pairs.items():
            v.sort(key=lambda x: x[0])
            self.starts[k] = [s for s, _ in v]
            self.approvals[k] = sorted(a for _, a in v if pd.notna(a))

    def get(self, keys, t):
        best = (0, 0)
        for k in sorted(keys):  # sorted -> ties resolved the same way every run
            if k not in self.pairs:
                continue
            n = bisect.bisect_left(self.starts[k], t - THREE_YEARS)
            if n <= best[0]:
                continue
            # approvals before t can only come from trials that started before t; drop those
            # from trials started in [t - 3y, t) so only "matured" trials count
            lo, hi = n, bisect.bisect_left(self.starts[k], t)
            young = sum(1 for _, a in self.pairs[k][lo:hi] if pd.notna(a) and a < t)
            best = (n, bisect.bisect_left(self.approvals[k], t) - young)
        return best


def main():
    tr = load_trials()
    ivkeys, raw_keys, ckeys, _ = build_keys(tr)
    tr["sponsor_key"] = tr["lead_sponsor"].map(norm_sponsor)
    pg = tr["phase"].map(PHASE_GROUP).fillna("na").tolist()
    # pub = the day a trial had both started and been registered: when it became visible
    t_list, sp_arr = tr["pub"].tolist(), tr["sponsor_key"].tolist()

    # ---- history of every interventional trial, by sponsor / drug / condition
    H = {n: History() for n in ["sp_all", "sp_p3", "dr_all", "dr_p1", "dr_p2", "dr_p3", "dr_p4",
                                "co_p2", "co_p3"]}
    key_rows = collections.defaultdict(list)
    for i, (t, s, g) in enumerate(zip(t_list, sp_arr, pg)):
        if s:
            H["sp_all"].add(s, t)
            if g == "p3":
                H["sp_p3"].add(s, t)
        for k in raw_keys[i]:
            H["dr_all"].add(k, t)
            key_rows[k].append(i)
            if g in ("p1", "p2", "p3", "p4"):
                H[f"dr_{g}"].add(k, t)
        if g in ("p2", "p3"):
            for k in ckeys[i]:
                H[f"co_{g}"].add(k, t)
    for h in H.values():
        h.freeze()
    key_t = {}
    for k, rows_ in key_rows.items():
        rows_.sort(key=lambda j: t_list[j])
        key_t[k] = [t_list[j] for j in rows_]

    def drug_history(focus, t, i):
        """Earlier trials (any phase) of the focus drugs."""
        prior, first = set(), None
        for k in focus:
            if k not in key_rows:
                continue
            n = bisect.bisect_left(key_t[k], t)
            if n == 0:
                continue
            first = key_t[k][0] if first is None or key_t[k][0] < first else first
            prior.update(key_rows[k][max(0, n - 3000):n])
        prior.discard(i)
        if not prior:
            return dict(n_sponsors=0, n_conditions=0, age=0.0, recent2y=0, same_cond_p2=0,
                        own_sponsor=0, other_sponsor=0)
        conds = set().union(*(ckeys[j] for j in prior))
        own = sum(1 for j in prior if sp_arr[i] and sp_arr[j] == sp_arr[i])
        return dict(n_sponsors=len({sp_arr[j] for j in prior if sp_arr[j]}), n_conditions=len(conds),
                    age=(t - first).days / 365.25,
                    recent2y=sum(1 for j in prior if t_list[j] >= t - TWO_YEARS),
                    same_cond_p2=sum(1 for j in prior if pg[j] == "p2" and ckeys[j] & ckeys[i]),
                    own_sponsor=own, other_sponsor=len(prior) - own)

    # ---- track records from all Phase 3 drug trials (any sponsor, any country)
    P3 = pd.read_parquet(PHASE3_PARQUET)
    pos = dict(zip(tr["nct_id"], range(len(tr))))
    sp_track, co_track = TrackRecord(), TrackRecord()
    for nct, a in zip(P3.nct_id, P3.approval_date):
        i = pos[nct]
        t0 = t_list[i]  # public date
        if sp_arr[i]:
            sp_track.add(sp_arr[i], t0, a)
        for k in ckeys[i]:
            co_track.add(k, t0, a)
    sp_track.freeze(), co_track.freeze()

    # ---- one row per labelled / scoring trial
    keep = P3[P3.in_labelled | P3.in_scoring | P3.in_status_check][
        ["nct_id", "focus_keys", "n_drug_groups", "n_background_drugs", "approval_date", "y",
         "in_labelled", "in_status_check"]]
    d = keep.merge(tr, on="nct_id")
    rows = []
    for r in d.itertuples(index=False):
        i, t, start = pos[r.nct_id], r.pub, r.t   # t = prediction time
        ivs, arms = json.loads(r.interventions_json), json.loads(r.arms_json)
        arm_types = [a.get("type") or "" for a in arms]
        iv_types = [iv.get("type") or "" for iv in ivs]
        names = " ".join(_s(iv.get("name")) for iv in ivs).lower()
        title = f"{_s(r.brief_title)} {_s(r.official_title)}"
        tl = title.lower()
        cond_text = " ".join(list(r.conditions) + list(r.condition_mesh)).lower()
        outcome_text = " ".join(r.primary_outcome_measures).lower()
        masking = _s(r.masking).split(" ")[0]
        countries = set(r.countries)
        inc_items, exc_items = count_items(_s(r.criteria))
        focus = set(r.focus_keys)
        dh = drug_history(focus, t, i)
        sp_n, sp_ok = sp_track.get([r.sponsor_key] if r.sponsor_key else [], t)
        co_n, co_ok = co_track.get(ckeys[i], t)
        rows.append({
            "nct_id": r.nct_id,
            "set": "labelled" if r.in_labelled else "status_check" if r.in_status_check else "scoring",
            "y": r.y if (r.in_labelled or r.in_status_check) else np.nan,
            "start_date": start, "prediction_date": t, "approval_date": r.approval_date,
            "registered_days_after_start": (r.first_submitted - start).days,
            "overall_status": r.overall_status, "why_stopped": r.why_stopped,
            "lead_sponsor": r.lead_sponsor, "sponsor_key": r.sponsor_key, "brief_title": r.brief_title,
            "focus_keys": sorted(focus), "leak_enrollment": np.log1p(_num(r.enrollment)),
            # ---- design: how rigorous / confirmatory the trial looks
            "design__randomized": float(r.allocation == "Randomized"),
            "design__model_parallel": float(r.intervention_model == "Parallel Assignment"),
            "design__model_single_group": float(r.intervention_model == "Single Group Assignment"),
            "design__model_crossover": float(r.intervention_model == "Crossover Assignment"),
            "design__masking_level": {"None": 0, "Single": 1, "Double": 2, "Triple": 3,
                                      "Quadruple": 4}.get(masking, np.nan),
            "design__purpose_treatment": float(r.primary_purpose == "Treatment"),
            "design__purpose_prevention": float(r.primary_purpose == "Prevention"),
            "design__number_of_arms": r.number_of_arms,
            "design__n_experimental_arms": arm_types.count("Experimental"),
            "design__has_placebo": float("Placebo Comparator" in arm_types or "placebo" in names),
            "design__has_active_comparator": float("Active Comparator" in arm_types),
            "design__n_primary_outcomes": r.n_primary_outcomes,
            "design__n_secondary_outcomes": r.n_secondary_outcomes,
            "design__has_dmc": {"Yes": 1.0, "No": 0.0}.get(r.has_dmc, np.nan),
            "design__n_interventions": len(ivs),
            "design__has_biological": float("Biological" in iv_types),
            "design__has_non_drug": float(any(x not in ("Drug", "Biological") for x in iv_types)),
            "design__with_approved_drugs": float(r.n_background_drugs > 0),
            "design__title_phase3b": float(bool(re.search(r"phase\s*(3|iii)\s*b\b", tl))),
            "design__title_extension": float(bool(re.search(r"extension|long[- ]term", tl))),
            "design__title_open_label": float("open-label" in tl or "open label" in tl),
            **{f"design__outcome_{k}": float(bool(re.search(p, outcome_text)))
               for k, p in OUTCOME_FLAGS.items()},
            # ---- sponsor: size and FDA track record
            "sponsor__n_collaborators": len(r.collaborators),
            "sponsor__has_industry_collab": float("Industry" in list(r.collaborator_classes)),
            "sponsor__log_prior_trials": np.log1p(H["sp_all"].before(r.sponsor_key, t)),
            "sponsor__log_prior_p3": np.log1p(H["sp_p3"].before(r.sponsor_key, t)),
            "sponsor__log_recent_3y_trials": np.log1p(H["sp_all"].max_window([r.sponsor_key], t, THREE_YEARS)),
            "sponsor__log_matured_p3": np.log1p(sp_n),
            "sponsor__p3_approval_rate": (sp_ok + 5 * 0.3) / (sp_n + 5),
            # ---- geography: scale of the trial
            "geo__log_n_sites": np.log1p(r.n_locations),
            "geo__n_countries": len(countries),
            "geo__has_europe": float(bool(countries & EUROPE)),
            "geo__has_east_asia": float(bool(countries & EAST_ASIA)),
            "geo__has_china": float("China" in countries),
            "geo__us_only": float(countries == {"United States"}),
            # ---- disease: how hard / crowded the indication is
            **{f"disease__{a}": float(bool(re.search(p, cond_text))) for a, p in AREAS.items()},
            "disease__n_conditions": len(r.conditions),
            "disease__log_prior_p3_same_condition": np.log1p(H["co_p3"].max_before(ckeys[i], t)),
            "disease__log_prior_p2_same_condition": np.log1p(H["co_p2"].max_before(ckeys[i], t)),
            "disease__log_recent_p3_same_condition": np.log1p(H["co_p3"].max_window(ckeys[i], t, THREE_YEARS)),
            "disease__log_matured_p3": np.log1p(co_n),
            "disease__p3_approval_rate": (co_ok + 5 * 0.3) / (co_n + 5),
            # ---- drug history: how far the sponsor has already pushed this drug
            "drug__log_prior_trials": np.log1p(H["dr_all"].max_before(focus, t)),
            "drug__log_prior_p1": np.log1p(H["dr_p1"].max_before(focus, t)),
            "drug__log_prior_p2": np.log1p(H["dr_p2"].max_before(focus, t)),
            "drug__log_prior_p3": np.log1p(H["dr_p3"].max_before(focus, t)),
            "drug__log_prior_p2_same_condition": np.log1p(dh["same_cond_p2"]),
            "drug__age_years": dh["age"],
            "drug__log_recent_2y_trials": np.log1p(dh["recent2y"]),
            "drug__log_n_sponsors_before": np.log1p(dh["n_sponsors"]),
            "drug__log_n_conditions_before": np.log1p(dh["n_conditions"]),
            "drug__log_prior_own_sponsor": np.log1p(dh["own_sponsor"]),
            "drug__log_prior_other_sponsors": np.log1p(dh["other_sponsor"]),
            # ---- eligibility: who can enrol
            "elig__log_criteria_chars": np.log1p(len(_s(r.criteria))),
            "elig__n_inclusion_items": inc_items,
            "elig__n_exclusion_items": exc_items,
            "elig__min_age": _num(r.min_age_years),
            "elig__max_age": _num(r.max_age_years, 100.0),
            "elig__pediatric": float(_num(r.max_age_years, 100.0) < 18),
            "elig__gender_all": float(r.gender == "All"),
            "elig__healthy_volunteers": float(r.healthy_volunteers in ("Accepts Healthy Volunteers", "Yes")),
            # ---- time
            "time__start_year": start.year + (start.month - 1) / 12,
            # ---- text for the TF-IDF model
            "text": strip_drug_names(" ".join([title, _s(r.brief_summary),
                                               " ".join(r.primary_outcome_measures)]),
                                     focus | set().union(*ivkeys[i], raw_keys[i]), drug_name_words(ivs)),
        })
    F = pd.DataFrame(rows)
    F.to_parquet(FEATURES_PARQUET, index=False)
    n_feat = sum("__" in c for c in F.columns)
    print(f"{len(F):,} rows ({(F.set == 'labelled').sum():,} labelled, {(F.set == 'scoring').sum():,} scoring), "
          f"{n_feat} features -> {FEATURES_PARQUET}")


if __name__ == "__main__":
    main()
