"""Step 2: first FDA approval date per drug, from the official Drugs@FDA files.

For every brand name and active ingredient in an NDA or BLA (generics = ANDA are
skipped), take the date of the application's first original approval (ORIG, AP).
FDA writes ingredients with salts ("NALDEMEDINE TOSYLATE") and, since 2017,
biologics with a 4-letter suffix ("aducanumab-avwa") and some with a prefix
("fam-trastuzumab deruxtecan", "ado-trastuzumab emtansine"); all are stripped so the
names match how trials write them.

Not covered by Drugs@FDA: vaccines, blood products and cell / gene therapies
(regulated by CBER). cohort.py drops trials of those products.

Input:  data/fda/extracted/{Applications,Products,Submissions}.txt
Run:    python -I src/fda.py
Out:    data/fda_first_approval.parquet  (key, first_approval)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I mode drops the script dir

import pandas as pd

from common import FDA_DIR, FDA_PARQUET, normalize_drug

_SALTS = re.compile(
    r"\b(tosylate|mesylate|dimesylate|besylate|camsylate|esylate|edisylate|napsylate|"
    r"hydrochloride|dihydrochloride|monohydrochloride|hcl|hydrobromide|bromide|chloride|"
    r"sulfate|bisulfate|phosphate|diphosphate|nitrate|acetate|diacetate|citrate|fumarate|"
    r"hemifumarate|maleate|tartrate|bitartrate|succinate|lactate|gluconate|malate|benzoate|"
    r"pamoate|xinafoate|trifenatate|oxalate|propionate|dipropionate|valerate|hyclate|"
    r"sodium|disodium|monosodium|potassium|dipotassium|calcium|magnesium|zinc|lysine|"
    r"arginine|meglumine|dimeglumine|tromethamine|olamine|erbumine|"
    r"monohydrate|dihydrate|trihydrate|hemihydrate|sesquihydrate|hydrate|anhydrous)\b")


def fda_key(text):
    if not isinstance(text, str):
        return None
    t = re.sub(r"\b(?:ado|fam|tbo|ziv)-", "", text.lower())  # prefixes: fam-trastuzumab deruxtecan
    t = re.sub(r"-[a-z]{4}\b", " ", t)  # biologic suffix: aducanumab-avwa
    return normalize_drug(_SALTS.sub(" ", t))


def build_first_approval():
    rd = lambda f: pd.read_csv(FDA_DIR / f, sep="\t", dtype=str, encoding="latin-1")
    apps, prods, subs = rd("Applications.txt"), rd("Products.txt"), rd("Submissions.txt")
    orig = subs[(subs.SubmissionType == "ORIG") & (subs.SubmissionStatus == "AP")].copy()
    orig["date"] = pd.to_datetime(orig.SubmissionStatusDate, errors="coerce")
    first_by_appl = orig.groupby("ApplNo").date.min()
    p = prods[prods.ApplNo.isin(apps[apps.ApplType.isin(["NDA", "BLA"])].ApplNo)].copy()
    p["date"] = p.ApplNo.map(first_by_appl)
    first = {}
    for name, ing, dt in zip(p.DrugName, p.ActiveIngredient, p.date):
        if pd.isna(dt):
            continue
        for k in ({fda_key(name)} | {fda_key(x) for x in str(ing).split(";")}) - {None}:
            if k not in first or dt < first[k]:
                first[k] = dt
    out = pd.DataFrame({"key": list(first), "first_approval": list(first.values())})
    out.to_parquet(FDA_PARQUET, index=False)
    return out


def load_first_approval():
    fa = pd.read_parquet(FDA_PARQUET) if FDA_PARQUET.exists() else build_first_approval()
    return dict(zip(fa.key, fa.first_approval))


if __name__ == "__main__":
    fa = build_first_approval()
    first = dict(zip(fa.key, fa.first_approval))
    print(f"{len(fa):,} approved drug keys -> {FDA_PARQUET}")
    for k in ["secukinumab", "semaglutide", "vericiguat", "naldemedine", "aducanumab",
              "evacetrapib", "solanezumab"]:
        print(f"  {k:12s} {first[k].date() if k in first else 'never approved'}")
