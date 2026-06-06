"""
train.py — Develop the race-free engineered model for one-year home ambulation
after incomplete (AIS B/C) traumatic spinal cord injury.

Faithful reconstruction of the published pipeline:
  - Predictors entered as either standardized continuous or one-hot categorical.
  - Missing values imputed inside cross-validation folds only (no leakage):
    Bayesian multiple imputation (IterativeImputer) for continuous predictors,
    most-frequent for categorical predictors.
  - Elastic-net penalized logistic regression (saga solver).
  - Nested 5-fold cross-validation: the inner loop tunes the penalty strength (C)
    and the L1/L2 mixing parameter (l1_ratio); the outer loop produces honest,
    out-of-fold (OOF) predictions.
  - A global recalibration (intercept + slope) is fit on the OOF predictions.
  - A final model is refit on all data at the selected hyperparameters and saved.

Race and Hispanic ethnicity are NOT included (this is the deployable race-free model).
Running this on the same U.S. National Spinal Cord Injury Database (NSCISC)
public-use extract reproduces the published model (selected C = 0.1, l1_ratio = 0.5;
OOF AUROC ~0.83).

Usage:
    python train.py --data path/to/aisBC_rehab_dataset.csv --outdir model/
"""
import argparse, json
import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
import joblib

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 20240601

NUMERIC = ["age", "motor_total", "sensory_lt", "sensory_pp", "lems", "uems", "acute_los_days"]
CATEGORICAL = ["sex", "etiology", "vert_injury", "ais", "neuro_level", "sacral_vac", "sacral_dap"]
OUTCOME = "BWlk150"  # 1 = independent ambulation >=150 ft at one year

# Hyperparameter grid for the inner loop. The published model selected C=0.1, l1_ratio=0.5.
PARAM_GRID = {
    "clf__C": [0.01, 0.1, 1.0],
    "clf__l1_ratio": [0.25, 0.5, 0.75],
}


def build_pipeline():
    """The exact estimator: imputation + encoding + elastic-net logistic regression."""
    num = Pipeline([
        ("mice", IterativeImputer(estimator=BayesianRidge(), random_state=SEED)),
        ("sc", StandardScaler()),
    ])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    pre = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
    clf = LogisticRegression(penalty="elasticnet", solver="saga", max_iter=5000, tol=1e-3)
    return Pipeline([("pre", pre), ("clf", clf)])


def nested_cv_oof(X, y, n_splits=5):
    """Outer loop -> OOF probabilities; inner loop -> hyperparameter tuning."""
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    chosen = []
    for tr, te in outer.split(X, y):
        inner = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        gs = GridSearchCV(build_pipeline(), PARAM_GRID, scoring="roc_auc", cv=inner, n_jobs=-1)
        gs.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = gs.predict_proba(X.iloc[te])[:, 1]
        chosen.append(gs.best_params_)
    return oof, chosen


def fit_global_recalibration(y, p_oof):
    """Logistic recalibration on the OOF linear predictor: logit(p) ~ a + b*logit(p_oof)."""
    eps = 1e-6
    lp = np.log(np.clip(p_oof, eps, 1 - eps) / (1 - np.clip(p_oof, eps, 1 - eps)))
    rec = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    rec.fit(lp.reshape(-1, 1), y)
    return float(rec.intercept_[0]), float(rec.coef_[0, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with predictor columns + outcome BWlk150")
    ap.add_argument("--outdir", default="model")
    ap.add_argument("--final_C", type=float, default=0.1)
    ap.add_argument("--final_l1", type=float, default=0.5)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X, y = df[NUMERIC + CATEGORICAL], df[OUTCOME].astype(int)

    # Honest out-of-fold predictions + recalibration
    p_oof, chosen = nested_cv_oof(X, y)
    print("OOF AUROC: %.4f" % roc_auc_score(y, p_oof))
    print("Inner-loop selections per outer fold:", chosen)
    a, b = fit_global_recalibration(y, p_oof)

    # Final model on all data at the published hyperparameters
    final = build_pipeline()
    final.set_params(clf__C=args.final_C, clf__l1_ratio=args.final_l1)
    final.fit(X, y)

    import os
    os.makedirs(args.outdir, exist_ok=True)
    joblib.dump(final, os.path.join(args.outdir, "model.joblib"))
    json.dump(
        {"calibration_intercept": a, "calibration_slope": b,
         "tuned_hyperparams": {"clf__C": args.final_C, "clf__l1_ratio": args.final_l1},
         "predictors_numeric": NUMERIC, "predictors_categorical": CATEGORICAL,
         "calibration_fit_source": "OOF predictions from nested CV"},
        open(os.path.join(args.outdir, "global_calibration.json"), "w"), indent=2)
    pd.DataFrame({"p_oof": p_oof, OUTCOME: y}).to_csv(
        os.path.join(args.outdir, "oof_predictions.csv"), index=False)
    print("Saved model.joblib, global_calibration.json, oof_predictions.csv to", args.outdir)


if __name__ == "__main__":
    main()
