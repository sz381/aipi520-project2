# Will this Phase 3 drug get FDA approval?

AIPI 520 · Project 2. Code and results for one question:

> Given an industry-sponsored **Phase 3 trial** (with at least one US site) of a drug that has **no FDA approval yet**,
> at the moment the trial becomes **publicly visible** (the later of its start and its registration), how likely is
> the drug to get its **first FDA approval within 8 years** of the trial’s start?

**What the results support:** a retrospective *ranking* experiment on matured labels. The model separates likely from unlikely approvals on later trials of drugs it has never seen (test AUC 0.76). The results do **not** show that it would have reached that level if run live in 2015 (training labels were partly decided later), and its probabilities are **not** reliable odds (they are over-confident on the test years). Features come from today’s registry records, which sponsors edit after the fact; without the historical record versions this cannot be fully excluded.

Who would use it: investors and acquirers deciding before a Phase 3 readout, and sponsors prioritising a portfolio.
Phase 3 is the most expensive stage (hundreds of millions of dollars) and its outcome is close to binary.

This README documents the code and results. Per course rules, the written report is a separate document written by the team without AI.

## Results at a glance

| | Value |
|---|---|
| Labelled trials | 3,589 Phase 3 trials started 2005–2017; 37.4% of their drugs were FDA-approved within 8 years |
| Split (by start year, grouped by drug) | train ≤2012: 2,141 · validation 2013–14: 578 · **test 2015–17: 870** (503 drugs). Every 2005–14 trial of a test drug is held out before any fitting or tuning |
| **Final model, test ROC-AUC** | **0.764** [95% CI 0.708–0.811, resampling whole drugs]; PR-AUC 0.623 (base rate 0.376) |
| Ranking | top 20% of test trials by score: **67%** approved; bottom 20%: **8%** |
| Today’s pipeline | 945 running Phase 3 trials (started 2018+, drug not approved yet, 8-year window still open on 2026-11-18) scored in `results/pipeline_forecasts.csv` |

| Model (test ROC-AUC) | |
|---|---|
| Best single feature, picked on validation (drug: number of conditions tested) | 0.713 |
| Logistic regression | 0.767 |
| Random forest | 0.760 |
| Gradient boosting | 0.757 |
| Text only (TF-IDF + logistic regression) | 0.694 |
| **Final: gradient boosting + text, 50/50** | **0.764** |

For context only (different labels, data and metrics, so not directly comparable): the papers in the course slides report 0.88 ROC-AUC for Phase II→III transition with proprietary multimodal data (InSilico Medicine), Phase III F1 = 0.847 on the TOP benchmark (HINT), and 0.73 AUC for predicting *termination* (Elkin & Zhu).

## Data

- **ClinicalTrials.gov** full dump: 613,113 records → 467,911 interventional trials. All of them are used for history features (earlier trials of the same drug, sponsor and condition); the model rows are Phase 3 trials.
- **Drugs@FDA**, the FDA’s official approval database: first original approval date (NDA/BLA, generics excluded) for every brand name and active ingredient.

## Label

- **New (focus) drugs.** A drug in the trial is *background* if, at the prediction time (see Features), it is already FDA-approved, already in a Phase 4 (post-marketing) trial, or already in 10+ earlier Phase 3 trials. The rest are the focus drugs. A drug is one intervention entry (its name plus the other names listed with it), each name expanded by one synonym hop (MK-3475 = pembrolizumab = Keytruda); synonyms are learned from the registry’s `other_name` fields.
- **y = 1** if any focus drug got its first FDA approval within 8 years of the trial start. FDA names are matched after stripping salts (naldemedine *tosylate*), biologic suffixes (aducanumab*-avwa*) and prefixes (*fam-*trastuzumab deruxtecan).
- **Labelled set:** industry lead sponsor, ≥1 US site, started 2005–2017 (so every 8-year window has closed), Completed or Terminated, not a vaccine / blood / cell / gene product (those are regulated by CBER and are missing from Drugs@FDA).
- **Label checks:** completed trials 40.7% approved vs terminated 17.3%; known drugs land correctly (secukinumab, semaglutide, naldemedine, upadacitinib, risankizumab → approved; evacetrapib, solanezumab, bitopertin → not).

## Features (76, computed as of the prediction time)

Prediction time = the later of the trial’s start date and its registration date: 44% of labelled trials were registered after they started (19% more than a month after), so on their start day they were not yet visible. History counts use only earlier trials that had both started **and been registered** by the prediction time (about 15% of earlier trials were registered only later). A trial whose drug was approved before the prediction time has no open question and is left out. The trial’s **own** design and text fields are today’s version of the record, not the version at registration.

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

- Temporal split, **grouped by drug**. The test drugs are held out first: every 2005–14 trial of a drug that appears in the 2015–17 test set is removed (2,719 → 2,424 development trials). Inside the development set, every choice (hyper-parameters, best tree model, text weight, calibration, baseline feature) is made on the validation years (402 trials), training on ≤2012 trials of other drugs (1,801); then models are refit on the whole development set and the test years are scored **once**.
- Why grouped: trials of the same drug share one outcome, and a 2012 trial’s label can be decided in 2016, after a 2015 test trial of the same drug started. Without grouping, 186 of 870 test trials would have their drug in train or validation, and the training label of the same drug alone predicts their test label with AUC 0.92; 140 of them share their drug with the validation set, which picks the settings.
- What this is: a backtest on matured labels. Labels of *other* drugs in training can still be decided after 2015, so it is not a forecast made with only what was known on 2015-01-01; a check that refits only on labels decided by 2015 is reported below.
- Gradient boosting, random forest and logistic regression on the structured features, a TF-IDF text model, and a blend of the best tree model with the text model.
- Probabilities: two versions are reported.
  - **Raw blend**: the 50/50 average of the gradient-boosting and text-model scores.
  - **Platt-calibrated**: the raw blend passed through a 1-D logistic regression fit on the validation-year forecasts. Whether to calibrate is decided on validation only, by 5-fold cross-validation inside the validation years (Brier 0.146 calibrated vs 0.180 raw), so the final model is calibrated.
  - On the test years the calibrated scores are **over-confident**: Brier 0.212 vs 0.194 for the raw blend; the top decile forecasts 0.96 and observes 0.71. Validation is much easier than test (AUC 0.862 vs 0.764), so the calibration learns too steep a slope.
  - So all scores are read as **rankings**, not odds; the ranking (AUC) is the same for both versions. `predict.py` shows both for test trials. For the pipeline, the calibration is fit on the 2015–17 forecasts (the most recent held-out years); it cannot be checked yet.
- 95% CIs resample whole drugs (503 drug clusters in test), because trials of one drug are correlated; resampling single trials gives a narrower 0.733–0.797.

## Checks

Every check is reported for the same two models (gradient boosting / final blend). Settings marked † let outcome information reach the model (the same drug on both sides, or a field known only after the trial); they are shown for comparison.

| Check | Gradient boosting | Final |
|---|---|---|
| Temporal, grouped by drug (the reported setting) | 0.757 | 0.764 |
| Temporal, same drugs allowed in training † | 0.780 | 0.792 |
| Random 5-fold CV † | 0.867 | 0.880 |
| Random 5-fold CV grouped by drug | 0.764 | 0.770 |
| Refit only on 2005–06 trials, whose labels were all decided by 2015 (n = 531; settings reused from the main tuning) | 0.682 | 0.687 |
| Test trials registered within 30 days of their start (n = 807) / later (n = 63) | 0.753 / 0.811 | 0.759 / 0.839 |
| Adding the 82 labelled-period trials with other final statuses (unknown, active, suspended) to every set | 0.769 | 0.779 |
| Without fields sponsors often edit later (site lists, outcome counts) | 0.757 | 0.766 |
| Adding actual enrollment (known only after the trial) † | 0.758 | 0.764 |
| Oncology (n = 131) / non-oncology (n = 739) test trials | 0.731 / 0.765 | 0.759 / 0.774 |

Reading:
- Most of the gap between random CV (0.880) and the reported 0.764 comes from the same drug appearing on both sides (grouped CV 0.770).
- On trials registered on time, where the registration-time forecast is closest to a start-day forecast, the AUC is 0.759, about the same as overall. The 63 late-registered test trials score higher (0.839); they are few, and late records may carry more after-the-fact information.
- The Completed/Terminated restriction does not drive the result: adding the other final statuses gives 0.779.
- The refit on labels decided by 2015 is lower (0.687), but (a) it trains on 531 trials instead of 2,424, so “less data” and “no later labels” cannot be separated, and (b) its hyper-parameters and blend weight come from the main tuning, which used validation labels decided up to 2022. It is a check on the age of the training labels, **not** a full strict backtest; that would also need tuning on labels known by 2015, leaving too few trials.

Figure 4 explains the **final tree + text blend**: each structured feature is shuffled individually while text predictions stay fixed; all trial text is shuffled together as a separate input group. Error bars are standard deviations over 10 shuffles, not confidence intervals. The text group contains many TF-IDF features, so its importance is not a comparison with an equally sized structured input. Shuffling text reduces the blend's AUC by about 0.029 on average.

Feature-group ablation with the selected settings held fixed: removing **drug history** and refitting the structured component costs the final blend 0.081 AUC (tree-only drop: 0.108). Removing text and using the tree alone costs 0.007 AUC. Individual permutation importance and feature-group ablation answer different questions: the former perturbs a fitted model, while the latter removes inputs and refits. These effects are not causal evidence.

## Using it: one trial in, one probability out

```bash
python src/predict.py NCT02420821 NCT03104374   # 2015–17 test trials: out-of-sample forecast + what happened
python src/predict.py --top 20                  # highest forecasts among Phase 3 trials running today
```

Test-trial forecasts come from models trained and tuned only on trials started up to 2014, without any trial of the same drug; the raw blend and the Platt-calibrated score are both shown. Pipeline forecasts come from models refit on all labelled trials (2005–2017), with calibration fit on the 2015–17 forecasts. Each pipeline trial has two numbers: `probability_at_start` (the model’s forecast at the trial’s prediction time) and `probability_now` (approval in the rest of the 8-year window, given none so far, using the time-to-approval curve of labelled trials; e.g. labelled trials not approved by year 5 were approved later only 10% of the time). The ranking uses `probability_now`. Figure 7 shows each drug’s highest trial forecast, not the drug’s overall chance.

## Limitations

- The label is **drug-level**: a trial counts as a success if its drug was approved, even if the approval rested on a different trial or indication.
- FDA only: approvals elsewhere count as failures, which is why the cohort needs a US site. CBER products are excluded.
- Name matching is imperfect. Code-name collisions (AT1001 was used for two different drugs) can mark a new drug as already approved; such trials drop out rather than being mislabelled.
- Registry records are edited after the fact (25% of approved trials’ records carry a brand name that did not exist when the trial started, e.g. “Repatha” in a 2013 trial; 0.6% of the others). Drug names are removed from the text and the name count is not a feature, but other fields (summary, outcomes, sites) may also have been edited; without the historical record versions this cannot be checked.
- Synonyms are learned from today’s records, which include names added later. This helps the label (more trials matched to their FDA approval), and it may link a drug’s earlier trials more completely when the drug was approved.
- Probabilities are over-confident on test (see above): use them to rank, not as odds.
- The evaluation is a backtest on matured labels, not a strict forecast as of 2015 (see Checks).
- The prediction time is the registration date when that is later than the start; the trial’s own fields are today’s version of the record. A true start-day or registration-day forecast would need the historical record versions.
- The labelled set keeps Completed / Terminated trials; a check with the other final statuses gives a similar AUC.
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
│   ├── explain.py        final-blend importance and ablation from saved model settings
│   ├── figures.py        results/fig1-8
│   ├── model_inputs_figure.py model-input dot matrix (can run independently)
│   └── predict.py        look up a trial's forecast
├── results/              metrics.json, test_predictions.csv, importance.csv, pipeline_forecasts.csv, fig1-8
└── data/                 raw XML, derived tables and the FDA download (gitignored)
```

Figures: `fig1_models` (model comparison), `fig2_hit_rates` (approval rate by fifth of forecast), `fig3_calibration`, `fig4_drivers` (final-blend permutation importance, including text as a group), `fig5_label_check`, `fig6_checks` (all for the final model), `fig7_pipeline` (top 15 drugs in today’s running Phase 3s, highest trial forecast per drug), `fig8_model_inputs` (dot matrix showing each model’s inputs). Generate the dot matrix alone with `python src/model_inputs_figure.py`. Recompute only the final-blend interpretation and figure 4 with `python src/explain.py`; this reuses saved settings and verifies that reconstructed test predictions match the reported results before updating interpretation outputs.

## AI use

Code, figures and this README were produced with an AI coding assistant (Claude), which the course allows for coding. The written report is not AI-assisted.
