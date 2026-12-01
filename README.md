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
| Labelled trials | 3,532 Phase 3 trials started 2005–2017; 37.3% of their drugs were FDA-approved within 8 years |
| Split (by start year) | train ≤2012: 2,088 · validation 2013–14: 578 · **test 2015–17: 866** |
| **Final model, test ROC-AUC** | **0.809** [95% CI 0.780–0.840]; PR-AUC 0.687 (base rate 0.378); Brier 0.173 (base rate 0.235) |
| Ranking | top 20% of test trials by forecast: **76%** approved; bottom 20%: **6%** |
| Today’s pipeline | 966 running Phase 3 trials (started 2018+, drug not approved yet) scored in `results/pipeline_forecasts.csv` |

| Model (test ROC-AUC) | |
|---|---|
| Best single feature, picked on validation (drug: number of conditions tested) | 0.716 |
| Logistic regression | 0.765 |
| Random forest | 0.795 |
| Gradient boosting | 0.799 |
| Text only (TF-IDF + logistic regression) | 0.725 |
| **Final: gradient boosting + text, 50/50, Platt-calibrated** | **0.809** |

For context only (different labels, data and metrics, so not directly comparable): the papers in the course slides report 0.88 ROC-AUC for Phase II→III transition with proprietary multimodal data (InSilico Medicine), Phase III F1 = 0.847 on the TOP benchmark (HINT), and 0.73 AUC for predicting *termination* (Elkin & Zhu).

## Data

- **ClinicalTrials.gov** full dump: 613,113 records → 467,911 interventional trials. All of them are used for history features (earlier trials of the same drug, sponsor and condition); the model rows are Phase 3 trials.
- **Drugs@FDA**, the FDA’s official approval database: first original approval date (NDA/BLA, generics excluded) for every brand name and active ingredient.

## Label

- **New (focus) drugs.** A drug in the trial is *background* if, when the trial started, it was already FDA-approved, already in a Phase 4 (post-marketing) trial, or already in 10+ earlier Phase 3 trials. The rest are the focus drugs. A drug is one intervention entry (its name plus the other names listed with it), each name expanded by one synonym hop (MK-3475 = pembrolizumab = Keytruda); synonyms are learned from the registry’s `other_name` fields.
- **y = 1** if any focus drug got its first FDA approval within 8 years of the trial start. FDA names are matched after stripping salts (naldemedine *tosylate*), biologic suffixes (aducanumab*-avwa*) and prefixes (*fam-*trastuzumab deruxtecan).
- **Labelled set:** industry lead sponsor, ≥1 US site, started 2005–2017 (so every 8-year window has closed), Completed or Terminated, not a vaccine / blood / cell / gene product (those are regulated by CBER and are missing from Drugs@FDA).
- **Label checks:** completed trials 40.5% approved vs terminated 17.3%; known drugs land correctly (secukinumab, semaglutide, naldemedine, upadacitinib, risankizumab → approved; evacetrapib, solanezumab, bitopertin → not).

## Features (76, all known on the day the trial started)

| Group | Examples | Why |
|---|---|---|
| Drug history | earlier trials of the drug (any phase, Phase 1/2/3), earlier Phase 2 in the same condition, years since its first trial, trials in the last 2 years, conditions and sponsors that tested it | how much evidence and investment the drug already has |
| Sponsor | earlier trials and Phase 3s, recent activity, past Phase 3 → approval rate (only approvals already visible, only Phase 3s ≥3 years old) | experience and track record with regulators |
| Disease | 12 therapeutic areas, earlier Phase 2/3 in the condition, past Phase 3 → approval rate in the condition | some indications are much harder than others |
| Trial design | randomisation, blinding, arms, placebo / active comparator, outcome counts and types, combined with an approved drug | how confirmatory and rigorous the trial is |
| Geography | sites, countries, Europe / East Asia, US-only | trial scale and regulatory footprint |
| Eligibility | criteria length and counts, age range, healthy volunteers | breadth of the target population |
| Start year | | drift in approval standards over time |
| Text | TF-IDF of title, summary, primary outcomes, **with the trial’s own drug names removed** | wording of the trial’s aims |

Deliberately **not** used: actual enrollment, trial status and posted results (known only afterwards), and the number of drug names in the record (approved drugs gain brand names in later record edits, which would leak the label).

## Models and evaluation

- Temporal split; every choice (hyper-parameters, best tree model, text weight, calibration) is made on the validation years, then models are refit on train + validation and the test years are scored **once**.
- Gradient boosting, random forest and logistic regression on the structured features, a TF-IDF text model, and a blend of the best tree model with the text model.
- Probabilities are Platt-calibrated on forward-in-time forecasts (validation years) because the 50/50 blend compresses them; calibration changes probabilities, not the ranking.
- Bootstrap 95% CIs on the test set.

## Checks

| Check | Test ROC-AUC |
|---|---|
| Temporal split (the reported setting) | 0.799 (gradient boosting) |
| Random 5-fold CV (rejected: trials of the same drug leak across folds) | 0.848 |
| Drugs never seen in train/validation (n = 683) | 0.792 |
| Without fields sponsors often edit later (site lists, outcome counts) | 0.802 |
| Adding actual enrollment (post-hoc; rejected) | 0.800 |
| Oncology / non-oncology test trials | 0.809 / 0.820 |

Feature-group ablation: removing **drug history** costs 0.12 AUC; every other group changes it by less than 0.02.

## Using it: one trial in, one probability out

```bash
python src/predict.py NCT02420821 NCT03104374   # 2015–17 test trials: out-of-sample forecast + what happened
python src/predict.py --top 20                  # highest forecasts among Phase 3 trials running today
```

Test-trial forecasts come from models trained only on trials started up to 2014. Pipeline forecasts come from models refit on all labelled trials (2005–2017), with calibration fit on the 2015–17 forecasts.

## Limitations

- The label is **drug-level**: a trial counts as a success if its drug was approved, even if the approval rested on a different trial or indication.
- FDA only: approvals elsewhere count as failures, which is why the cohort needs a US site. CBER products are excluded.
- Name matching is imperfect. Code-name collisions (AT1001 was used for two different drugs) can mark a new drug as already approved; such trials drop out rather than being mislabelled.
- Registry records are edited after the fact. Brand names were removed from the text and the editable-fields check shows little effect, but some post-hoc information may remain.
- Calibration is good in the middle but the highest decile is about 8 points over-confident (forecast 0.88, observed 0.80).
- Several trials of the same drug share one outcome, so rows are correlated; the temporal split and the unseen-drug check address this.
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
│   ├── modeling.py       split, models, tuning, text model, bootstrap
│   ├── train.py          training, evaluation, checks, calibration, pipeline forecasts
│   ├── figures.py        results/fig1-7
│   └── predict.py        look up a trial's forecast
├── results/              metrics.json, test_predictions.csv, importance.csv, pipeline_forecasts.csv, fig1-7
└── data/                 raw XML, derived tables and the FDA download (gitignored)
```

Figures: `fig1_models` (model comparison), `fig2_hit_rates` (approval rate by fifth of forecast), `fig3_calibration`, `fig4_drivers` (permutation importance), `fig5_label_check`, `fig6_checks`, `fig7_pipeline` (top 15 drugs in today’s running Phase 3s).

## AI use

Code, figures and this README were produced with an AI coding assistant (Claude), which the course allows for coding. The written report is not AI-assisted.
