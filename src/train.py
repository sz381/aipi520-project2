"""Step 5: train, evaluate, check, and score today's Phase 3 pipeline.

Evaluation (temporal, grouped by drug): train on trials started <= 2012, choose
every setting on 2013-14 (validation), then refit on train + validation and score
the 2015-17 test trials once. Trials of the same drug share one outcome, and a
training trial's label can be decided years after a later trial started, so a
model fit on drug X's 2012 trial would "know" how drug X's 2016 trial ends. So the
test drugs are held out first: every 2005-14 trial of a drug that is in the test set
is dropped from the development data, and tuning, blend weight, calibration and the
baseline choice all happen inside what is left (tuning also drops training trials
of validation drugs). The labels of other drugs are still matured 8-year outcomes:
this is a backtest on matured labels, not a forecast made with only what was known
on 2015-01-01. A separate check refits on trials whose labels were decided before
2015, but it reuses the main settings, so it is not a full strict backtest either.

Deployment: after evaluation, the chosen models are refit on all labelled
trials (2005-2017) and applied to the scoring set (Phase 3 trials started
2018+ whose drug has no FDA approval yet). Only trials that are still running and
still inside their 8-year window on the data snapshot date go into
results/pipeline_forecasts.csv. The model's probability is "at the trial's start";
a trial that has run for years without approval has less time left, so the file
also gives `probability_now`: the chance of approval in the rest of the window,
given no approval so far, using the time-to-approval curve of labelled trials.

Run:  python src/train.py
Out:  results/metrics.json, results/test_predictions.csv, results/importance.csv,
      results/pipeline_forecasts.csv
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from common import FEATURES_PARQUET, RANDOM_STATE, RESULTS_DIR, TRIALS_PARQUET, WINDOW_YEARS
from modeling import (GROUPS, TEXT_C, TextModel, bootstrap_ci, drug_clusters, feature_cols, make_model,
                      shares_drug, split, tune)

STOP_REASONS = {
    "efficacy / futility": r"futil|efficac|lack of (benefit|response|effect)|did not meet|endpoint|interim",
    "safety": r"safety|toxic|adverse",
    "business / strategic": r"business|strateg|sponsor decision|commercial|portfolio|company decision|"
                            r"funding|financial|priorit",
    "slow enrollment": r"enrol|accrual|recruit",
}
ONGOING = {"Recruiting", "Active, not recruiting", "Not yet recruiting", "Enrolling by invitation"}
# fields that sponsors often edit after the trial (site lists, outcome lists)
EDITABLE = ("geo__", "design__n_primary_outcomes", "design__n_secondary_outcomes")
CHECK_DRUGS = ["secukinumab", "semaglutide", "naldemedine", "upadacitinib", "risankizumab",
               "evacetrapib", "solanezumab", "bitopertin"]


def stop_reason(s):
    if not isinstance(s, str):
        return "not given"
    for k, p in STOP_REASONS.items():
        if re.search(p, s.lower()):
            return k
    return "other"


def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, np.clip(p, 0, 1))}


def quintile_rates(y, p):
    o = np.argsort(-np.asarray(p))
    return [float(x.mean()) for x in np.array_split(np.asarray(y)[o], 5)]


def calibration(y, p, bins=10):
    o = np.argsort(np.asarray(p))
    y, p = np.asarray(y)[o], np.asarray(p)[o]
    return [{"mean_pred": float(pp.mean()), "observed": float(yy.mean()), "n": len(yy)}
            for pp, yy in zip(np.array_split(p, bins), np.array_split(y, bins))]


def logit(p):
    p = np.clip(np.asarray(p), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(oof, y):
    """Platt scaling: a 1-D logistic regression on the logit of the raw score."""
    return LogisticRegression().fit(logit(oof), y)


LABELS_BY_2015_BEFORE = pd.Timestamp("2007-01-01")  # 8-year labels decided before 2015-01-01


def main():
    F = pd.read_parquet(FEATURES_PARQUET)
    L = F[F.set == "labelled"].reset_index(drop=True)
    S = F[F.set == "scoring"].reset_index(drop=True)
    tr_all, va_all, te = split(L)
    trva_all = pd.concat([tr_all, va_all])
    # 1) hold out the test drugs first: no trial of a test drug is used for anything
    #    (fitting, tuning, blend weight, calibration, baseline choice)
    trva = trva_all[~shares_drug(trva_all, te)]               # development set
    va = trva[trva.start_date.dt.year > tr_all.start_date.dt.year.max()]
    # 2) inside the development set, tuning trains on trials whose drug is not in validation
    tr = trva[trva.start_date.dt.year <= tr_all.start_date.dt.year.max()]
    tr = tr[~shares_drug(tr, va)]
    groups_te = drug_clusters(te.focus_keys)
    cols = feature_cols(L)
    R = {"data": {"n_labelled": len(L), "n_train": len(tr_all), "n_val": len(va_all), "n_test": len(te),
                  "n_val_used_for_tuning": len(va),
                  "n_train_used_for_tuning": len(tr), "n_trainval_used_for_test": len(trva),
                  "n_test_drug_clusters": int(len(np.unique(groups_te))),
                  "n_scoring": len(S), "n_features": len(cols),
                  "approval_rate": {"all": L.y.mean(), "train": tr_all.y.mean(), "val": va_all.y.mean(),
                                    "test": te.y.mean()}}}
    assert not any(shares_drug(d, te).any() for d in (tr, va, trva)), "a test drug leaked into development"
    print(f"labelled {len(L):,} (train {len(tr_all):,} / val {len(va_all):,} / test {len(te):,}), "
          f"approval rate {L.y.mean():.1%}; scoring {len(S):,}; {len(cols)} features")
    print(f"  drug-grouped: test drugs held out -> development {len(trva):,} of {len(trva_all):,}; "
          f"tuning train {len(tr):,} / val {len(va):,}; "
          f"{R['data']['n_test_drug_clusters']} drugs in test")

    # ---- label sanity checks
    st = L.groupby("overall_status").y.agg(["mean", "size"])
    term = L[L.overall_status == "Terminated"].assign(reason=lambda d: d.why_stopped.map(stop_reason))
    R["label_check"] = {
        "by_status": {k: {"rate": float(v["mean"]), "n": int(v["size"])} for k, v in st.iterrows()},
        "terminated_by_reason": {k: {"rate": float(v["mean"]), "n": int(v["size"])}
                                 for k, v in term.groupby("reason").y.agg(["mean", "size"]).iterrows()},
        "known_drugs": {d: {"n_trials": int(m.sum()), "label": float(L.y[m].mean())}
                        for d in CHECK_DRUGS if (m := L.focus_keys.map(lambda ks: d in ks)).any()},
    }

    # ---- baseline: the single most predictive feature, picked on validation
    def oriented_auc(c, d):
        x = d[c].fillna(d[c].median())
        return roc_auc_score(d.y, x) if x.nunique() > 1 else 0.5
    best_feat = max(cols, key=lambda c: abs(oriented_auc(c, va) - 0.5))
    sign = 1 if oriented_auc(best_feat, va) >= 0.5 else -1
    base_te = sign * te[best_feat].fillna(trva[best_feat].median())
    R["baseline_single_feature"] = {"feature": best_feat, "roc_auc": roc_auc_score(te.y, base_te),
                                    "pr_auc": average_precision_score(te.y, base_te)}

    # ---- models: tuned on validation, refit on train+val, scored once on test
    params, val_p, test_p = {}, {}, {}
    for kind in ["logreg", "rf", "hgb"]:
        _, params[kind] = tune(kind, tr, va, cols)
        val_p[kind] = make_model(kind, params[kind]).fit(tr[cols], tr.y).predict_proba(va[cols])[:, 1]
        test_p[kind] = make_model(kind, params[kind]).fit(trva[cols], trva.y).predict_proba(te[cols])[:, 1]
        print(f"  {kind:6s} val {roc_auc_score(va.y, val_p[kind]):.3f} test {roc_auc_score(te.y, test_p[kind]):.3f}")
    text_c = max(TEXT_C, key=lambda C: roc_auc_score(va.y, TextModel(C).fit(tr).predict(va)))
    val_p["text"] = TextModel(text_c).fit(tr).predict(va)
    test_p["text"] = TextModel(text_c).fit(trva).predict(te)
    tree = max(["rf", "hgb"], key=lambda k: roc_auc_score(va.y, val_p[k]))
    w = max([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            key=lambda w: roc_auc_score(va.y, (1 - w) * val_p[tree] + w * val_p["text"]))
    val_p["final"] = (1 - w) * val_p[tree] + w * val_p["text"]
    test_p["final"] = (1 - w) * test_p[tree] + w * test_p["text"]

    def fit_both(train, test, c=cols):
        """(tree, final-blend) scores for `test` from models fit on `train` (AUC needs no calibration)."""
        pt = make_model(tree, params[tree]).fit(train[c], train.y).predict_proba(test[c])[:, 1]
        return pt, (1 - w) * pt + w * TextModel(text_c).fit(train).predict(test)

    # calibrate or not? decided on validation only: Platt fit on 4/5 of the validation
    # forecasts, scored on the other 1/5 (5 folds), against the raw blend on the same trials
    cal_cv = np.zeros(len(va))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(va, va.y):
        cal_cv[b] = fit_platt(val_p["final"][a], va.y.values[a]).predict_proba(logit(val_p["final"][b]))[:, 1]
    val_brier = {"raw": brier_score_loss(va.y, val_p["final"]), "platt_cv": brier_score_loss(va.y, cal_cv)}
    use_platt = val_brier["platt_cv"] < val_brier["raw"]
    R["final_model"] = {"tree": tree, "tree_params": params[tree], "text_C": text_c, "text_weight": w,
                        "calibration_choice": {"validation_brier": val_brier, "use_platt": bool(use_platt)},
                        "all_params": params}
    R["models"] = {k: {"val_auc": roc_auc_score(va.y, val_p[k]), **metrics(te.y, test_p[k]),
                       **bootstrap_ci(te.y.values, test_p[k], groups_te)}
                   for k in ["logreg", "rf", "hgb", "text", "final"]}
    R["models"]["final"]["ci_resampling_trials_not_drugs"] = bootstrap_ci(te.y.values, test_p["final"])
    R["models"]["base_rate"] = {"roc_auc": 0.5, "pr_auc": float(te.y.mean()),
                                "brier": brier_score_loss(te.y, np.full(len(te), trva.y.mean()))}
    # Platt fit on all validation-year forecasts (temporal); used only if the validation
    # check above says it helps. Both versions are reported on test.
    platt = fit_platt(val_p["final"], va.y)
    p_raw = test_p["final"]
    p_platt = platt.predict_proba(logit(p_raw))[:, 1]
    test_p["final"] = p_platt if use_platt else p_raw
    R["models"]["final"]["brier_uncalibrated"] = brier_score_loss(te.y, p_raw)
    R["models"]["final"]["brier_platt"] = brier_score_loss(te.y, p_platt)
    R["models"]["final"]["brier"] = brier_score_loss(te.y, test_p["final"])
    R["calibration_uncalibrated"] = calibration(te.y, p_raw)
    R["calibration_platt"] = calibration(te.y, p_platt)
    p = test_p["final"]
    R["hit_rates"] = {"by_quintile": quintile_rates(te.y, p),
                      "top10": float(te.y.values[np.argsort(-p)[: len(p) // 10]].mean())}
    R["calibration"] = calibration(te.y, p)
    f = R["models"]["final"]
    print(f"  final = {tree} + text (w={w}): test AUC {f['roc_auc']:.3f} "
          f"[{f['roc_auc_ci'][0]:.3f}-{f['roc_auc_ci'][1]:.3f}, drug-cluster bootstrap], PR-AUC {f['pr_auc']:.3f}, "
          f"Brier {f['brier']:.3f} (raw {f['brier_uncalibrated']:.3f}, Platt {f['brier_platt']:.3f}; "
          f"validation chose {'Platt' if use_platt else 'raw'}: {val_brier}) | single-feature baseline "
          f"{R['baseline_single_feature']['roc_auc']:.3f} ({best_feat})")

    # ---- interpretation (structured tree model)
    m = make_model(tree, params[tree]).fit(trva[cols], trva.y)
    pi = permutation_importance(m, te[cols], te.y, scoring="roc_auc", n_repeats=10,
                                random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": cols, "importance": pi.importances_mean, "std": pi.importances_std})
    lr = make_model("logreg", params["logreg"]).fit(trva[cols], trva.y)
    imp["logreg_coef_std"] = lr[-1].coef_[0][: len(cols)]
    imp.sort_values("importance", ascending=False).to_csv(RESULTS_DIR / "importance.csv", index=False)
    R["ablation_change_when_removed"] = {}
    for g in GROUPS:
        c = feature_cols(L, [x for x in GROUPS if x != g])
        if len(c) == len(cols):
            continue
        p_ = make_model(tree, params[tree]).fit(trva[c], trva.y).predict_proba(te[c])[:, 1]
        R["ablation_change_when_removed"][g] = roc_auc_score(te.y, p_) - R["models"][tree]["roc_auc"]

    # ---- checks: every one reported for the tree model AND the final blend
    def both(pt, pf, y=te.y):
        return {"tree": roc_auc_score(y, pt), "final": roc_auc_score(y, pf)}
    groups_all = drug_clusters(L.focus_keys)
    cv = {}
    for name, splitter, g in [("random_5fold_cv", StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), None),
                              ("drug_grouped_5fold_cv", StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE), groups_all)]:
        ot, of = np.zeros(len(L)), np.zeros(len(L))
        for a, b in splitter.split(L, L.y, g):
            ot[b], of[b] = fit_both(L.iloc[a], L.iloc[b])
        cv[name] = both(ot, of, L.y)
    # refit only on trials whose label was decided before 2015 (hyper-parameters and blend
    # weight are reused from the main tuning, which saw later labels: not a full strict backtest)
    early = trva[trva.start_date < LABELS_BY_2015_BEFORE]
    c_ed = [c for c in cols if not c.startswith(EDITABLE)]
    onc = te.disease__oncology.values == 1
    on_time = te.registered_days_after_start.values <= 30   # registered within a month of the start
    # sensitivity: also use labelled-period trials with other final statuses (unknown, active, ...)
    L2 = pd.concat([L, F[F.set == "status_check"]]).reset_index(drop=True)
    tr2, va2, te2 = split(L2)
    dev2 = pd.concat([tr2, va2])
    dev2 = dev2[~shares_drug(dev2, te2)]
    R["checks"] = {
        "temporal_drug_grouped": both(test_p[tree], p),
        "temporal_not_grouped": both(*fit_both(trva_all, te)),
        "n_test_sharing_drug_with_trainval": int(shares_drug(te, trva_all).sum()),
        **cv,
        "train_labels_decided_by_2015": {"n_train": len(early), **both(*fit_both(early, te))},
        "without_editable_fields": both(*fit_both(trva, te, c_ed)),
        "with_actual_enrollment": both(*fit_both(trva, te, cols + ["leak_enrollment"])),
        "registered_within_30_days": {"n": int(on_time.sum()), "rate": float(te.y[on_time].mean()),
                                      **both(test_p[tree][on_time], p[on_time], te.y[on_time])},
        "registered_later": {"n": int((~on_time).sum()), "rate": float(te.y[~on_time].mean()),
                             **both(test_p[tree][~on_time], p[~on_time], te.y[~on_time])},
        "with_other_status_trials": {"n_added": int((F.set == "status_check").sum()), "n_test": len(te2),
                                     **both(*fit_both(dev2, te2), te2.y)},
        "oncology": {"n": int(onc.sum()), "rate": float(te.y[onc].mean()), **both(test_p[tree][onc], p[onc], te.y[onc])},
        "non_oncology": {"n": int((~onc).sum()), "rate": float(te.y[~onc].mean()),
                         **both(test_p[tree][~onc], p[~onc], te.y[~onc])},
    }
    for k, v in R["checks"].items():
        if isinstance(v, dict):
            print(f"  check {k:28s} tree {v['tree']:.3f}  final {v['final']:.3f}" + (f"  (n_train={v['n_train']})" if "n_train" in v else ""))
    pd.DataFrame({"nct_id": te.nct_id, "y": te.y, "final": p, "final_uncalibrated": p_raw, "final_platt": p_platt,
                  **{k: test_p[k] for k in ["logreg", "rf", "hgb", "text"]}}) \
        .to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    # ---- deployment: refit on every labelled trial, score today's open Phase 3s
    tree_all = make_model(tree, params[tree]).fit(L[cols], L.y)
    text_all = TextModel(text_c).fit(L)
    raw = (1 - w) * tree_all.predict_proba(S[cols])[:, 1] + w * text_all.predict(S)
    if use_platt:
        # the 2015-17 forecasts are a forward-in-time holdout: fit the deployment calibration there
        raw = fit_platt(p_raw, te.y).predict_proba(logit(raw))[:, 1]
    S["probability_at_start"] = raw
    as_of = pd.read_parquet(TRIALS_PARQUET, columns=["first_submitted"]).first_submitted.max()
    window = pd.Timedelta(days=round(365.25 * WINDOW_YEARS))
    S = S[S.overall_status.isin(ONGOING) & (S.start_date <= as_of) & (S.start_date + window > as_of)] \
        .reset_index(drop=True)
    # P(approved in the rest of the window | not approved yet) = p (1 - G(a)) / (1 - p G(a)),
    # G(a) = share of approved labelled trials that were approved within a years of the start
    lag = np.sort(((L.approval_date - L.start_date).dt.days / 365.25)[L.y == 1].values)
    S["years_since_start"] = (as_of - S.start_date).dt.days / 365.25
    G = np.searchsorted(lag, S.years_since_start.values, side="right") / len(lag)
    p0 = S.probability_at_start.values
    S["probability_now"] = p0 * (1 - G) / (1 - p0 * G)
    S.assign(focus_drugs=S.focus_keys.map(lambda ks: ", ".join(ks[:4])), start_year=S.start_date.dt.year) \
        .sort_values("probability_now", ascending=False)[
        ["nct_id", "probability_now", "probability_at_start", "years_since_start", "brief_title",
         "lead_sponsor", "start_year", "overall_status", "focus_drugs"]] \
        .to_csv(RESULTS_DIR / "pipeline_forecasts.csv", index=False)
    R["pipeline"] = {"as_of": str(as_of.date()), "n": len(S),
                     "mean_probability_at_start": float(S.probability_at_start.mean()),
                     "mean_probability_now": float(S.probability_now.mean())}

    json.dump(R, open(RESULTS_DIR / "metrics.json", "w"), indent=2, default=float)
    print(f"wrote metrics.json, test_predictions.csv, importance.csv, pipeline_forecasts.csv "
          f"({len(S):,} forecasts as of {as_of.date()})")


if __name__ == "__main__":
    main()
