# Data access

This project uses the **National Spinal Cord Injury Statistical Center (NSCISC)
public-use research dataset**. The data are **not redistributed in this repository**.

## How to obtain the data
1. Request the NSCISC public-use dataset through the NSCISC (University of Alabama
   at Birmingham) per their current data-use procedures.
2. Restrict to incomplete traumatic injuries graded **AIS B or C at rehabilitation
   admission**, injury years used in development (2011–2021).
3. Construct the analysis variables listed below.

## Analysis variables
The predictor definitions, source NSCISC fields, coding, and cohort frequencies are
documented in **eTable 2** of the manuscript supplement (the data dictionary). The
modeling columns expected by the code are:

- Continuous: `age`, `motor_total`, `sensory_lt`, `sensory_pp`, `lems`, `uems`,
  `acute_los_days`
- Categorical: `sex`, `etiology`, `vert_injury`, `ais`, `neuro_level`,
  `sacral_vac`, `sacral_dap`
- Outcome: `BWlk150` (1 = independent ambulation ≥ 150 ft at one year)
- Equity strata (for `evaluate.py`): `insurance`, `race_ethnicity`, `sex_group`,
  `age_group`  (used only to audit fairness; **not** model inputs)

Categorical codes follow the NSCISC data dictionary (e.g., etiology and neurological
level are entered as their NSCISC codes). `race_ethnicity` and `hispanic` are used
**only** for the equity audit and are excluded from the deployed model.
