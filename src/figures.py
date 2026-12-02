"""Step 6: figures (slide-ready, light background, large type).

Reads results/metrics.json, test_predictions.csv, importance.csv, pipeline_forecasts.csv.
Out:  results/fig1_models.png ... fig8_model_inputs.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FEATURES_PARQUET, RESULTS_DIR
from model_inputs_figure import plot_model_inputs

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#a3a29b", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 15, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold",
    "axes.titlesize": 17, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "xtick.labelsize": 14, "ytick.labelsize": 14,
})

NAMES = {
    "drug__log_prior_trials": "Drug: earlier trials (any phase)",
    "drug__log_prior_p1": "Drug: earlier Phase 1 trials",
    "drug__log_prior_p2": "Drug: earlier Phase 2 trials",
    "drug__log_prior_p3": "Drug: earlier Phase 3 trials",
    "drug__log_prior_p2_same_condition": "Drug: earlier Phase 2 in same condition",
    "drug__age_years": "Drug: years since its first trial",
    "drug__log_recent_2y_trials": "Drug: trials in the last 2 years",
    "drug__log_n_sponsors_before": "Drug: sponsors that tested it",
    "drug__log_n_conditions_before": "Drug: conditions tested",
    "drug__log_prior_own_sponsor": "Drug: earlier trials by same sponsor",
    "drug__log_prior_other_sponsors": "Drug: earlier trials by other sponsors",
    "sponsor__log_prior_trials": "Sponsor: earlier trials",
    "sponsor__log_prior_p3": "Sponsor: earlier Phase 3 trials",
    "sponsor__log_recent_3y_trials": "Sponsor: trials in last 3 years",
    "sponsor__p3_approval_rate": "Sponsor: past Phase 3 → approval rate",
    "sponsor__log_matured_p3": "Sponsor: matured Phase 3 trials",
    "sponsor__n_collaborators": "Sponsor: collaborators",
    "disease__p3_approval_rate": "Disease: past Phase 3 → approval rate",
    "disease__log_matured_p3": "Disease: matured Phase 3 in condition",
    "disease__log_prior_p3_same_condition": "Disease: earlier Phase 3 in condition",
    "disease__log_prior_p2_same_condition": "Disease: earlier Phase 2 in condition",
    "disease__log_recent_p3_same_condition": "Disease: Phase 3s in condition, last 3 yrs",
    "disease__oncology": "Disease: oncology",
    "disease__n_conditions": "Disease: conditions listed",
    "design__n_secondary_outcomes": "Design: secondary outcomes",
    "design__n_primary_outcomes": "Design: primary outcomes",
    "design__masking_level": "Design: blinding level",
    "design__randomized": "Design: randomised",
    "design__has_placebo": "Design: placebo arm",
    "design__has_active_comparator": "Design: active comparator",
    "design__number_of_arms": "Design: arms",
    "design__n_new_drugs": "Design: new drugs in trial",
    "design__with_approved_drugs": "Design: combined with approved drug",
    "design__title_extension": "Design: extension / long-term study",
    "design__title_open_label": "Design: open-label",
    "design__has_dmc": "Design: data monitoring committee",
    "geo__log_n_sites": "Geography: sites",
    "geo__n_countries": "Geography: countries",
    "geo__has_europe": "Geography: European site",
    "geo__has_east_asia": "Geography: East Asian site",
    "geo__us_only": "Geography: US-only trial",
    "elig__max_age": "Eligibility: max age",
    "elig__min_age": "Eligibility: min age",
    "elig__log_criteria_chars": "Eligibility: criteria length",
    "elig__n_exclusion_items": "Eligibility: exclusion criteria",
    "elig__n_inclusion_items": "Eligibility: inclusion criteria",
    "time__start_year": "Start year",
}
MODEL_NAMES = {"baseline": "Best single feature", "logreg": "Logistic regression",
               "rf": "Random forest", "hgb": "Gradient boosting", "text": "Text only (TF-IDF)",
               "final": "Final: tree + text blend"}


def display_name(keys):
    """Most readable drug name: the shortest all-letter key (an INN like 'zasocitinib'),
    else the first key (a code like 'mk1026')."""
    words = sorted((k for k in keys if k.isalpha() and len(k) >= 5), key=len)
    return words[0] if words else sorted(keys)[0]


def pretty(c):
    return NAMES.get(c, c.replace("__", ": ").replace("_", " "))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


def label_bars(ax, bars, fmt):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, fmt.format(r.get_height()),
                ha="center", color=INK2, fontsize=13)


def plot_drivers():
    """Explain the final blend; separate the whole text input from single features."""
    importance = pd.read_csv(RESULTS_DIR / "importance.csv")
    if not importance.model.eq("final_blend").all():
        raise ValueError("Run explain.py or train.py to generate final-blend importance first")
    structured = importance[importance.input_kind == "structured_feature"].nlargest(10, "importance")
    text = importance[importance.input_kind == "text_group"]
    shown = pd.concat([structured, text])
    fig, ax = plt.subplots(figsize=(10.8, 6.8))
    yy = np.r_[np.arange(len(structured)), len(structured) + 0.7]
    ax.barh(yy, shown.importance, xerr=shown["std"], height=0.6,
            color=[BLUE] * len(structured) + [AQUA],
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 0})
    labels = [pretty(f) for f in structured.feature] + ["Text: all trial text (group)"]
    ax.set_yticks(yy, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, lw=1)
    ax.axhline(len(structured) - 0.15, color=GRID, lw=1, ls="--")
    ax.set_xlabel("Drop in final-blend test AUC when input is shuffled")
    ax.set_title("What drives the final blend")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.text(0.5, 0.025,
             "Text is shuffled as one group; other rows are single features.\n"
             "Bars show mean AUC drop; error bars show SD across 10 shuffles.",
             ha="center", color=INK2, fontsize=10)
    fig.savefig(RESULTS_DIR / "fig4_drivers.png", dpi=200)
    plt.close(fig)
    print("wrote fig4_drivers.png")


def main():
    M = json.load(open(RESULTS_DIR / "metrics.json"))
    plot_model_inputs(M)
    base_rate = M["data"]["approval_rate"]["test"]

    # ---- fig1: model comparison, test ROC-AUC with 95% CI
    order = ["logreg", "rf", "hgb", "text", "final"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b = M["baseline_single_feature"]
    rows = [("baseline", b["roc_auc"], None)] + [(k, M["models"][k]["roc_auc"], M["models"][k]["roc_auc_ci"]) for k in order]
    for i, (k, auc, ci) in enumerate(rows):
        c = BLUE if k == "final" else MUTED
        if ci is not None:
            ax.plot(ci, [i, i], color=c, lw=3, solid_capstyle="round")
        ax.plot(auc, i, "o", color=c, ms=11, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text((ci[1] if ci is not None else auc) + 0.006, i, f"{auc:.3f}", va="center", color=INK2, fontsize=14)
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.text(0.503, -0.6, "chance", color=INK2, fontsize=12, va="center")
    ax.set_yticks(range(len(rows)), [MODEL_NAMES[k] for k, _, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.48, 0.92)
    ax.set_xlabel("Test ROC-AUC (trials started 2015–17), 95% CI resampling whole drugs")
    ax.set_title("Predicting FDA approval from a Phase 3 trial")
    save(fig, "fig1_models.png")

    # ---- fig2: approval rate by fifth of predicted probability
    q = M["hit_rates"]["by_quintile"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(5), q, width=0.65, color=[BLUE, BLUE, MUTED, MUTED, MUTED])
    label_bars(ax, bars, "{:.0%}")
    ax.axhline(base_rate, color=INK2, lw=1, ls="--")
    ax.text(4.45, base_rate + 0.01, f"average {base_rate:.0%}", color=INK2, fontsize=12, ha="right")
    ax.set_xticks(range(5), ["top 20%", "2nd", "3rd", "4th", "bottom 20%"])
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, max(q) * 1.18)
    ax.set_ylabel("Share FDA-approved within 8 years")
    ax.set_title("Test trials ranked by model score")
    save(fig, "fig2_hit_rates.png")

    # ---- fig3: calibration
    # both versions on test; the final model's version (chosen on validation) is drawn in blue
    fm, used_platt = M["models"]["final"], M["final_model"]["calibration_choice"]["use_platt"]
    curves = [("raw blend", M["calibration_uncalibrated"], fm["brier_uncalibrated"], not used_platt),
              ("Platt-calibrated", M["calibration_platt"], fm["brier_platt"], used_platt)]
    fig, ax = plt.subplots(figsize=(6.4, 6))
    lim = max(0.85, max(c[k] for _, cal, _, _ in curves for c in cal for k in ("mean_pred", "observed")) + 0.05)
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1.2, ls="--", label="perfect calibration")
    for name, cal, brier, used in curves:
        ax.plot([c["mean_pred"] for c in cal], [c["observed"] for c in cal], "o-",
                color=BLUE if used else MUTED, lw=2.5 if used else 2, ms=9 if used else 7,
                label=f"{name} (Brier {brier:.3f}){' - final model' if used else ''}")
    ax.set_xlim(0, lim), ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability (test deciles)")
    ax.set_ylabel("Observed approval rate")
    ax.set_title("Calibration on the test years")
    ax.legend(loc="upper left", fontsize=12)
    save(fig, "fig3_calibration.png")

    # ---- fig4: final-blend importance, including the whole text input
    plot_drivers()

    # ---- fig5: label sanity check
    lc = M["label_check"]
    rows = [("Completed", lc["by_status"]["Completed"])] + [("Terminated (all)", lc["by_status"]["Terminated"])]
    rows += sorted(((f"Terminated: {k}", v) for k, v in lc["terminated_by_reason"].items()), key=lambda r: -r[1]["rate"])
    fig, ax = plt.subplots(figsize=(10, 5))
    yy = np.arange(len(rows))
    bars = ax.barh(yy, [r[1]["rate"] for r in rows], height=0.6, color=[BLUE] + [MUTED] * (len(rows) - 1))
    for yi, r in zip(yy, rows):
        ax.text(r[1]["rate"] + 0.005, yi, f"{r[1]['rate']:.0%}  (n={r[1]['n']:,})", va="center", color=INK2, fontsize=13)
    ax.set_yticks(yy, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, max(r[1]["rate"] for r in rows) * 1.35)
    ax.set_xlabel("Share labelled 'FDA-approved within 8 years'")
    ax.set_title("Label check: approval rate by trial status")
    save(fig, "fig5_label_check.png")

    # ---- fig6: checks, all for the final model (blend)
    # blue = the reported setting and variations of it; orange = settings that let outcome
    # information reach the model (same drug on both sides, or a post-hoc field)
    c = M["checks"]
    rows = [("Temporal, drug-grouped (reported)", c["temporal_drug_grouped"]["final"], BLUE),
            (f"Test trials registered within 30 days (n={c['registered_within_30_days']['n']})",
             c["registered_within_30_days"]["final"], BLUE),
            (f"+ {c['with_other_status_trials']['n_added']} trials with other final statuses",
             c["with_other_status_trials"]["final"], BLUE),
            ("Without editable fields (sites, outcome counts)", c["without_editable_fields"]["final"], BLUE),
            ("Random 5-fold CV, grouped by drug", c["drug_grouped_5fold_cv"]["final"], BLUE),
            (f"Train only on labels known by 2015 (n={c['train_labels_decided_by_2015']['n_train']})",
             c["train_labels_decided_by_2015"]["final"], BLUE),
            ("Temporal, same drugs allowed in training", c["temporal_not_grouped"]["final"], ORANGE),
            ("Random 5-fold CV", c["random_5fold_cv"]["final"], ORANGE),
            ("+ actual enrollment (post-hoc)", c["with_actual_enrollment"]["final"], ORANGE)]
    fig, ax = plt.subplots(figsize=(10, 6))
    yy = np.arange(len(rows))
    ax.barh(yy, [r[1] for r in rows], height=0.6, color=[r[2] for r in rows])
    for yi, r in zip(yy, rows):
        ax.text(r[1] + 0.004, yi, f"{r[1]:.3f}", va="center", color=INK2, fontsize=13)
    ax.set_yticks(yy, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.5, max(r[1] for r in rows) + 0.05)
    ax.set_xlabel("ROC-AUC of the final model")
    ax.legend(handles=[matplotlib.patches.Patch(color=BLUE, label="reported setting & variants"),
                       matplotlib.patches.Patch(color=ORANGE, label="outcome info leaks in")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=11, frameon=False)
    ax.set_title("Checks", pad=34)
    save(fig, "fig6_checks.png")

    # ---- fig7: today's pipeline
    # one row per drug: the highest forecast among its running Phase 3s (a trial-level
    # number, not the drug's overall chance), as of the data snapshot
    S = pd.read_csv(RESULTS_DIR / "pipeline_forecasts.csv").rename(columns={"probability_now": "probability"})
    keys = pd.read_parquet(FEATURES_PARQUET, columns=["nct_id", "focus_keys"])
    S = S.merge(keys, on="nct_id").assign(drug=lambda d: d.focus_keys.map(display_name))
    D = (S.sort_values("probability", ascending=False).groupby("drug", sort=False)
         .agg(probability=("probability", "first"), sponsor=("lead_sponsor", "first"),
              n_trials=("nct_id", "size")).reset_index().head(15))
    fig, ax = plt.subplots(figsize=(11, 7))
    yy = np.arange(len(D))
    ax.barh(yy, D.probability, height=0.6, color=AQUA)
    for yi, p in zip(yy, D.probability):
        ax.text(p + 0.005, yi, f"{p:.0%}", va="center", color=INK2, fontsize=12)
    short = lambda s: s.split(",")[0].replace(" Pharmaceuticals", "").replace(" Corporation", "")[:20]
    labels = [f"{d} · {short(s)} ({n} trial{'s' if n > 1 else ''})"
              for d, s, n in zip(D.drug, D.sponsor, D.n_trials)]
    ax.set_yticks(yy, labels, fontsize=12)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, min(1.0, S.probability.max() + 0.12))
    ax.set_xlabel("Highest trial score: chance of approval before the trial's 8-year mark")
    ax.set_title(f"Running Phase 3s on {M['pipeline']['as_of']}: top 15 drugs")
    save(fig, "fig7_pipeline.png")


if __name__ == "__main__":
    main()
