"""Explain the selected final blend using the original development/test split.

Run: python src/explain.py
Reuses settings in metrics.json, verifies reconstructed test predictions, and
updates only importance.csv, interpretation/ablation metadata, and fig4_drivers.
No tuning or selection is repeated.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FEATURES_PARQUET, RANDOM_STATE, RESULTS_DIR
from modeling import GROUPS, TextModel, feature_cols, make_model, shares_drug, split


def blend_importance(tree_model, text_scores, test, cols, text_weight, n_repeats=10):
    """Permutation importance of the *blend*, holding the fitted models fixed.

    Structured inputs are shuffled individually. All TF-IDF text is shuffled as
    one group. Cached text predictions can be permuted because TextModel predicts
    each row independently with an already-fitted vectorizer and classifier.
    Use identical row permutations for every input to reduce Monte Carlo noise.
    Platt calibration is unnecessary here: the selected increasing transform
    preserves the ROC-AUC ranking of the raw blend.
    """
    text_scores = np.asarray(text_scores)
    X = test[cols].copy()
    tree_scores = tree_model.predict_proba(X)[:, 1]
    blend_scores = (1 - text_weight) * tree_scores + text_weight * text_scores
    baseline = roc_auc_score(test.y, blend_scores)
    rng = np.random.default_rng(RANDOM_STATE)
    permutations = [rng.permutation(len(test)) for _ in range(n_repeats)]
    rows = []

    for col in cols:
        original = X[col].to_numpy(copy=True)
        drops = []
        for order in permutations:
            X[col] = original[order]
            perturbed = ((1 - text_weight) * tree_model.predict_proba(X)[:, 1]
                         + text_weight * text_scores)
            drops.append(baseline - roc_auc_score(test.y, perturbed))
        X[col] = original
        rows.append({"feature": col, "importance": np.mean(drops), "std": np.std(drops),
                     "input_kind": "structured_feature", "model": "final_blend"})

    drops = [baseline - roc_auc_score(
        test.y, (1 - text_weight) * tree_scores + text_weight * text_scores[order])
        for order in permutations]
    rows.append({"feature": "text", "importance": np.mean(drops), "std": np.std(drops),
                 "input_kind": "text_group", "model": "final_blend"})
    metadata = {"model": "final_blend", "baseline_roc_auc": float(baseline),
                "text_weight": float(text_weight), "n_repeats": n_repeats,
                "method": "permutation importance of fixed fitted models, raw blend ROC-AUC",
                "structured_scope": "one feature at a time",
                "text_scope": "all trial text shuffled together as one input group",
                "error_bars": "standard deviation across permutations, not confidence intervals"}
    return pd.DataFrame(rows).sort_values("importance", ascending=False), metadata


def blend_ablation(train, test, cols, kind, params, text_scores, text_weight,
                   tree_scores, baseline):
    """Refit the tree without each feature group; keep text and weight fixed.

    With text removed, the unchanged tree is the sole remaining component.
    These are ablations with fixed selected settings, not a new tuning exercise.
    """
    changes = {}
    for group in GROUPS:
        remaining = [c for c in cols if not c.startswith(group + "__")]
        model = make_model(kind, params).fit(train[remaining], train.y)
        scores = ((1 - text_weight) * model.predict_proba(test[remaining])[:, 1]
                  + text_weight * text_scores)
        changes[group] = float(roc_auc_score(test.y, scores) - baseline)
    changes["text"] = float(roc_auc_score(test.y, tree_scores) - baseline)
    return changes


def main():
    with (RESULTS_DIR / "metrics.json").open() as source:
        report = json.load(source)
    F = pd.read_parquet(FEATURES_PARQUET)
    L = F[F.set == "labelled"].reset_index(drop=True)
    train, validation, test = split(L)
    development = pd.concat([train, validation])
    development = development[~shares_drug(development, test)]
    assert not shares_drug(development, test).any()
    cols = feature_cols(L)
    config = report["final_model"]
    tree = make_model(config["tree"], config["tree_params"]).fit(development[cols], development.y)
    text_scores = TextModel(config["text_C"]).fit(development).predict(test)
    tree_scores = tree.predict_proba(test[cols])[:, 1]
    scores = (1 - config["text_weight"]) * tree_scores + config["text_weight"] * text_scores

    # An explanation must refer to the same predictions as the reported results.
    saved = pd.read_csv(RESULTS_DIR / "test_predictions.csv").set_index("nct_id")
    assert set(saved.index) == set(test.nct_id), "test membership changed; rerun train.py"
    saved = saved.loc[test.nct_id]
    np.testing.assert_allclose(saved.y, test.y)
    np.testing.assert_allclose(saved.final_uncalibrated, scores, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(saved[config["tree"]], tree_scores, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(saved.text, text_scores, rtol=1e-8, atol=1e-10)
    print("Verified: reconstructed predictions match the reported final blend.", flush=True)

    importance, metadata = blend_importance(tree, text_scores, test, cols, config["text_weight"])
    changes = blend_ablation(development, test, cols, config["tree"], config["tree_params"],
                             text_scores, config["text_weight"], tree_scores,
                             metadata["baseline_roc_auc"])
    importance.to_csv(RESULTS_DIR / "importance.csv", index=False)
    report["interpretation"] = metadata
    report["ablation_change_when_removed_final"] = changes
    with (RESULTS_DIR / "metrics.json").open("w") as target:
        json.dump(report, target, indent=2, default=float)
        target.write("\n")

    from figures import plot_drivers
    plot_drivers()
    print(importance.head(12).to_string(index=False))
    print("Final-blend ablation changes:", changes)


if __name__ == "__main__":
    main()
