# Will this Phase 3 drug get FDA approval?

AIPI 520 · Project 2. Code and results for one question:

> Given an industry-sponsored **Phase 3 trial** (with at least one US site) of a drug that has **no FDA approval yet**,
> what is the probability that the drug gets its **first FDA approval within 8 years** of the trial’s start?

Who would use it: investors and acquirers deciding before a Phase 3 readout, and sponsors prioritising a portfolio.
Phase 3 is the most expensive stage (hundreds of millions of dollars) and its outcome is close to binary.

This README documents the code and results. Per course rules, the written report is a separate document written by the team without AI.

## Results at a glance

| | Value |
|---|---|
| Labelled trials | 3,618 Phase 3 trials started 2005–2017; 37.7% of their drugs were FDA-approved within 8 years |
| Split (by start year, grouped by drug) | train ≤2012: 2,168 · validation 2013–14: 579 · **test 2015–17: 871** (503 drugs). Training sets leave out every trial of a drug that is in the set being evaluated |
| **Final model, test ROC-AUC** | **0.770** [95% CI 0.714–0.817, resampling whole drugs]; PR-AUC 0.651 (base rate 0.377) |
| Ranking | top 20% of test trials by forecast: **69%** approved; bottom 20%: **7%** |
| Today’s pipeline | 945 running Phase 3 trials (started 2018+, drug not approved yet, 8-year window still open on 2026-11-18) scored in `results/pipeline_forecasts.csv` |

| Model (test ROC-AUC) | |
|---|---|
| Best single feature, picked on validation (drug: number of conditions tested) | 0.716 |
| Logistic regression | 0.765 |
| Random forest | 0.767 |
| Gradient boosting | 0.762 |
| Text only (TF-IDF + logistic regression) | 0.692 |
| **Final: gradient boosting 70% + text 30%** | **0.770** |

For context only (different labels, data and metrics, so not directly comparable): the papers in the course slides report 0.88 ROC-AUC for Phase II→III transition with proprietary multimodal data (InSilico Medicine), Phase III F1 = 0.847 on the TOP benchmark (HINT), and 0.73 AUC for predicting *termination* (Elkin & Zhu).

## Data

- **ClinicalTrials.gov** full dump: 613,113 records → 467,911 interventional trials. All of them are used for history features (earlier trials of the same drug, sponsor and condition); the model rows are Phase 3 trials.
- **Drugs@FDA**, the FDA’s official approval database: first original approval date (NDA/BLA, generics excluded) for every brand name and active ingredient.

## Label

- **New (focus) drugs.** A drug in the trial is *background* if, when the trial started, it was already FDA-approved, already in a Phase 4 (post-marketing) trial, or already in 10+ earlier Phase 3 trials. The rest are the focus drugs. A drug is one intervention entry (its name plus the other names listed with it), each name expanded by one synonym hop (MK-3475 = pembrolizumab = Keytruda); synonyms are learned from the registry’s `other_name` fields.
- **y = 1** if any focus drug got its first FDA approval within 8 years of the trial start. FDA names are matched after stripping salts (naldemedine *tosylate*), biologic suffixes (aducanumab*-avwa*) and prefixes (*fam-*trastuzumab deruxtecan).
- **Labelled set:** industry lead sponsor, ≥1 US site, started 2005–2017 (so every 8-year window has closed), Completed or Terminated, not a vaccine / blood / cell / gene product (those are regulated by CBER and are missing from Drugs@FDA).
- **Label checks:** completed trials 40.9% approved vs terminated 17.4%; known drugs land correctly (secukinumab, semaglutide, naldemedine, upadacitinib, risankizumab → approved; evacetrapib, solanezumab, bitopertin → not).

## Features (76, all known on the day the trial started)

History counts only use earlier trials that had both started **and been publicly registered** before the trial started: about 12% of earlier trials were registered only later.

| Group | Examples | Why |
|---|---|---|
| Drug history | earlier trials of the drug (any phase, Phase 1/2/3), earlier Phase 2 in the same condition, years since its first trial, trials in the last 2 years, conditions and sponsors that tested it | how much evidence and investment the drug already has |
| Sponsor | earlier trials and Phase 3s, recent activity, past Phase 3 → approval rate (only approvals already visible, only Phase 3s ≥3 years old) | experience and track record with regulators |
| Disease | 12 therapeutic areas, earlier Phase 2/3 in the condition, past Phase 3 → approval rate in the condition | some indications are much harder than others |
| Trial design | randomisation, blinding, arms, placebo / active comparator, outcome counts and types, combined with an approved drug | how confirmatory and rigorous the trial is |
| Geography | sites, countries, Europe / East Asia, US-only | trial scale and regulatory footprint |
| Eligibility | criteria length and counts, age range, healthy volunteers | breadth of the target population |
| Start year | | drift in approval standards over time |
| Text | TF-IDF of title, summary, primary outcomes, **with the trial’s own drug names removed** (single words, words of multi-word names, and split code names such as “ISIS 304801”) | wording of the trial’s aims |

Deliberately **not** used: actual enrollment, trial status and posted results (known only afterwards), and the number of drug names in the record (approved drugs gain brand names in later record edits, which would leak the label).

## Models and evaluation

- Temporal split, **grouped by drug**; every choice (hyper-parameters, best tree model, text weight, calibration) is made on the validation years, then models are refit on train + validation and the test years are scored **once**.
- Why grouped: trials of the same drug share one outcome, and a 2012 trial’s label can be decided in 2016, after a 2015 test trial of the same drug started. Without grouping, 187 of 871 test trials had their drug in training, and the training label of the same drug alone predicts their test label with AUC 0.94. Training sets therefore leave out every trial whose focus drug is in the set being evaluated.
- What this is: a backtest on matured labels. Labels of *other* drugs in training can still be decided after 2015, so it is not a forecast made with only what was known on 2015-01-01; the strict version is reported as a check below.
- Gradient boosting, random forest and logistic regression on the structured features, a TF-IDF text model, and a blend of the best tree model with the text model.
- Probabilities: a Platt calibration fit on the validation years was the pre-set rule, and it made the test probabilities **worse** (Brier 0.205 vs 0.188 uncalibrated; the top decile forecasts 0.93 and observes 0.72). Validation was easier than test (AUC 0.815 vs 0.770), so the calibration learned too steep a slope. Both are reported; the ranking (AUC) is unaffected. For deployment the calibration is fit on the 2015–17 forecasts, which were close to calibrated already.
- 95% CIs resample whole drugs (503 drug clusters in test), because trials of one drug are correlated; resampling single trials gives a narrower 0.738–0.801.

## Checks

Every check is reported for the same two models (gradient boosting / final blend).

| Check | Gradient boosting | Final |
|---|---|---|
| Temporal, grouped by drug (the reported setting) | 0.762 | 0.770 |
| Temporal, same drugs allowed in training (rejected) | 0.777 | 0.791 |
| Random 5-fold CV (rejected) | 0.838 | 0.864 |
| Random 5-fold CV grouped by drug | 0.766 | 0.776 |
| Strict as of 2015: train only on 2005–06 trials, whose labels were all decided by 2015 (n = 551) | 0.707 | 0.707 |
| Without fields sponsors often edit later (site lists, outcome counts) | 0.760 | 0.770 |
| Adding actual enrollment (post-hoc; rejected) | 0.764 | 0.771 |
| Oncology (n = 131) / non-oncology (n = 740) test trials | 0.729 / 0.773 | 0.754 / 0.782 |

Reading: most of the gap between random CV (0.864) and the reported 0.770 comes from the same drug appearing on both sides (grouped CV 0.776). The strict as-of-2015 setting is lower (0.707), but it trains on 551 trials instead of 2,452, so it mixes “less data” with “no future labels” and cannot separate them.

Feature-group ablation (gradient boosting): removing **drug history** costs 0.13 AUC; every other group changes it by 0.01 or less.

## Using it: one trial in, one probability out

```bash
python src/predict.py NCT02420821 NCT03104374   # 2015–17 test trials: out-of-sample forecast + what happened
python src/predict.py --top 20                  # highest forecasts among Phase 3 trials running today
```

Test-trial forecasts come from models trained only on trials started up to 2014, without any trial of the same drug. Pipeline forecasts come from models refit on all labelled trials (2005–2017), with calibration fit on the 2015–17 forecasts. Each pipeline trial has two numbers: `probability_at_start` (the model’s forecast at the trial’s start) and `probability_now` (approval in the rest of the 8-year window, given none so far, using the time-to-approval curve of labelled trials; e.g. labelled trials not approved by year 5 were approved later only 10% of the time). The ranking uses `probability_now`. Figure 7 shows each drug’s highest trial forecast, not the drug’s overall chance.

## Limitations

- The label is **drug-level**: a trial counts as a success if its drug was approved, even if the approval rested on a different trial or indication.
- FDA only: approvals elsewhere count as failures, which is why the cohort needs a US site. CBER products are excluded.
- Name matching is imperfect. Code-name collisions (AT1001 was used for two different drugs) can mark a new drug as already approved; such trials drop out rather than being mislabelled.
- Registry records are edited after the fact (25% of approved trials’ records carry a brand name that did not exist when the trial started, e.g. “Repatha” in a 2013 trial; 0.5% of the others). Drug names are removed from the text and the name count is not a feature, but other fields (summary, outcomes, sites) may also have been edited; without the historical record versions this cannot be checked.
- Synonyms are learned from today’s records, which include names added later. This helps the label (more trials matched to their FDA approval), and it may link a drug’s earlier trials more completely when the drug was approved.
- Calibration on test is over-confident at the top (see above).
- The evaluation is a backtest on matured labels, not a strict forecast as of 2015 (see Checks).
- `probability_now` assumes the timing of approval does not depend on the features.
- Pipeline forecasts cannot be validated yet.

## How to run

Requirements: `requirements.txt` installed in `.venv`. Data:

1. ClinicalTrials.gov full dump unzipped into `data/raw/` (one `NCT*/NCT*.xml` file per trial).
2. Drugs@FDA (~6 MB zip from fda.gov) unzipped into `data/fda/extracted/`:
   ```bash
   mkdir -p data/fda/extracted && curl -sSfL -o data/fda/drugsatfda.zip https://www.fda.gov/media/89850/download && unzip -q -o data/fda/drugsatfda.zip -d data/fda/extracted
   ```

Then, from the repository root: `./run_all.sh` (about 8 minutes). Scripts that read downloaded files run with `python -I`. Every step is deterministic.

## Layout

```
.
├── README.md
├── run_all.sh
├── requirements.txt
├── trials_data_students.ipynb   course starter notebook
├── src/
│   ├── common.py         paths, constants, name normalisation
│   ├── parse_trials.py   XML -> data/trials.parquet
│   ├── fda.py            Drugs@FDA -> first approval date per drug name
│   ├── drugs.py          drug / condition keys, synonym map
│   ├── cohort.py         Phase 3 trials, focus drugs, labels, labelled + scoring sets
│   ├── features.py       time-safe features
│   ├── modeling.py       split, drug clusters, models, tuning, text model, bootstrap
│   ├── train.py          training, evaluation, checks, calibration, pipeline forecasts
│   ├── figures.py        results/fig1-7
│   └── predict.py        look up a trial's forecast
├── results/              metrics.json, test_predictions.csv, importance.csv, pipeline_forecasts.csv, fig1-7
└── data/                 raw XML, derived tables and the FDA download (gitignored)
```

Figures: `fig1_models` (model comparison), `fig2_hit_rates` (approval rate by fifth of forecast), `fig3_calibration`, `fig4_drivers` (permutation importance), `fig5_label_check`, `fig6_checks` (all for the final model), `fig7_pipeline` (top 15 drugs in today’s running Phase 3s, highest trial forecast per drug).

## AI use

Code, figures and this README were produced with an AI coding assistant (Claude), which the course allows for coding. The written report is not AI-assisted.
