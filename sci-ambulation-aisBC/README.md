# One-Year Home Ambulation After Incomplete (AIS B/C) Traumatic SCI

An interpretable, **race-free** prognostic model that estimates the probability of
independent home ambulation (walking ≥ 150 ft) one year after incomplete
(ASIA Impairment Scale [AIS] B or C) traumatic spinal cord injury, using variables
available at rehabilitation admission. The model is internally cross-validated and
temporally validated, ships with a built-in equity (fairness) evaluation, and is
deployed as a transparent calculator that returns per-prediction feature contributions.

> **Research use only.** This model has not undergone independent external (geographic)
> validation or regulatory review and must **not** be used to guide individual patient care.

This repository accompanies the manuscript and reproduces its model, supplementary
tables, and calculator.

---

## Model card (summary)

| | |
|---|---|
| **Target** | P(independent ambulation ≥ 150 ft at 1 year), binary |
| **Population** | Incomplete (AIS B/C) traumatic SCI, U.S. NSCISC public-use data, injuries 2011–2021 |
| **Development sample** | n = 2224 (916 AIS B, 1308 AIS C; 974 [43.8%] ambulatory at 1 year) |
| **Estimator** | Elastic-net penalized logistic regression (saga), C = 0.1, l1_ratio = 0.5 |
| **Predictors** | Age, total/upper/lower-extremity motor scores, light-touch & pinprick sensory scores, acute-care length of stay, sex, injury etiology, vertebral injury, neurological level, AIS grade, sacral sparing (VAC, DAP). **Race/ethnicity excluded.** |
| **Missing data** | Bayesian multiple imputation (continuous) / most-frequent (categorical), inside CV folds only |
| **Validation** | Nested 5-fold CV (out-of-fold) + within-registry temporal validation (developed ≤2015, applied 2016–2020); TRIPOD type 2b |
| **Discrimination** | Out-of-fold AUROC ≈ 0.832; equitable across insurance, race/ethnicity, sex, age |
| **Calibration** | Excellent overall; an insurance-linked calibration gap is documented (over-prediction for Medicaid, under-prediction for private) |
| **Recalibration** | Global logistic recalibration fit on out-of-fold predictions: `p_cal = σ(a + b·logit(p_raw))` |
| **Reporting standard** | TRIPOD+AI |

Coefficients correspond to **eTable 3**; predictor definitions and codes to **eTable 2**;
race-free subgroup performance to **eTable 6**; payer-missingness sensitivity to **eTable 7**.

---

## Repository structure

```
.
├── README.md
├── LICENSE                     # confirm license/author before release
├── CITATION.cff
├── requirements.txt
├── model/
│   ├── model.joblib            # fitted race-free engineered pipeline
│   └── global_calibration.json # recalibration intercept/slope (+ provenance)
├── src/
│   ├── train.py                # full pipeline: nested CV + recalibration -> artifacts
│   ├── evaluate.py             # overall + subgroup metrics with bootstrap CIs (eTables 6/7)
│   └── predict.py              # single-patient recalibrated prediction + contributions
├── app/
│   └── streamlit_app.py        # interactive calculator (Streamlit)
├── web/
│   └── sci_ambulation_calculator.html   # standalone, dependency-free calculator
├── results/                    # released analysis tables (CSV)
└── data/
    └── README_data.md          # data access (NSCISC) + dictionary pointer
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Predict for one patient** (no retraining needed):

```bash
python src/predict.py --patient examples/patient.json
```

**Reproduce subgroup metrics** (eTables 6/7 and the fairness evaluation) from a CSV
that contains the outcome, the out-of-fold probability, and the stratifying columns:

```bash
python src/evaluate.py --data data/aisBC_dataset_with_oof.csv
```

**Retrain from scratch** on the NSCISC extract (regenerates `model/`):

```bash
python src/train.py --data data/aisBC_rehab_dataset.csv --outdir model/
```

**Run the calculator** — open `web/sci_ambulation_calculator.html` in any browser
(runs entirely client-side; no data leaves the machine), or:

```bash
streamlit run app/streamlit_app.py
```

The standalone HTML calculator embeds the model coefficients, scaler parameters, and
recalibration directly; its output matches `model.joblib` to floating-point precision.

---

## Data availability

The model was developed on the **National Spinal Cord Injury Statistical Center
(NSCISC) public-use dataset**, which is distributed by NSCISC and is **not
redistributed here**. See [`data/README_data.md`](data/README_data.md) for access
instructions and the variable dictionary (mirrored in eTable 2). The released
analysis tables in [`results/`](results/) contain only aggregate, de-identified
summaries.

---

## Citation

If you use this model or code, please cite the manuscript. Update the fields below
to the published venue/year/DOI before release.

```
Patel S, Nischal N, Hines K, Jallo J, Harrop JS, Prasad A.
Development and temporal validation of an interpretable model for one-year home
ambulation after incomplete (AIS B/C) traumatic spinal cord injury: clinical
utility and equity. <Journal>. <Year>. doi:<DOI>
```

(See `CITATION.cff`.)

## License

A permissive **MIT** license is included as a placeholder — **confirm the author,
year, and your institution's policy** before publishing the repository.

## Disclaimer

This software is provided for research and educational purposes only. It is not a
medical device, has not been externally validated or cleared by any regulatory
body, and must not be used to direct clinical care.
