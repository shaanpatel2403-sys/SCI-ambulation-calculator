"""
predict.py — Recalibrated single-patient prediction with per-feature contributions.

Loads the saved model and global recalibration and returns the predicted
probability of one-year home ambulation, matching the web/Streamlit calculator
exactly (p_cal = sigmoid(a + b * logit(p_raw))).

Usage:
    python predict.py --model model/model.joblib --calib model/global_calibration.json \
        --patient patient.json

where patient.json holds the predictor values, e.g.:
    {"age": 32, "motor_total": 58, "sensory_lt": 80, "sensory_pp": 70,
     "lems": 28, "uems": 25, "acute_los_days": 9,
     "sex": "1", "etiology": "1.0", "vert_injury": "1.0", "ais": "C",
     "neuro_level": "T10", "sacral_vac": "0.0", "sacral_dap": "1.0"}

Categorical values must match the codes used in training (see eTable 2 and the
data dictionary). Unknown categories contribute zero (handle_unknown='ignore').
"""
import argparse, json
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

NUMERIC = ["age", "motor_total", "sensory_lt", "sensory_pp", "lems", "uems", "acute_los_days"]
CATEGORICAL = ["sex", "etiology", "vert_injury", "ais", "neuro_level", "sacral_vac", "sacral_dap"]


def apply_calibration(p_raw, a, b):
    p_raw = np.clip(p_raw, 1e-6, 1 - 1e-6)
    lp = np.log(p_raw / (1 - p_raw))
    return 1.0 / (1.0 + np.exp(-(a + b * lp)))


def contributions(model, patient):
    """Per-feature contribution to the linear predictor (log-odds), for interpretability."""
    pre = model.named_steps["pre"]; clf = model.named_steps["clf"]
    X = pd.DataFrame([{k: patient.get(k) for k in NUMERIC + CATEGORICAL}])
    z = pre.transform(X)[0]
    names = pre.get_feature_names_out()
    coefs = clf.coef_[0]
    contrib = {n: float(c * v) for n, c, v in zip(names, coefs, z) if abs(c) > 1e-9}
    return dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/model.joblib")
    ap.add_argument("--calib", default="model/global_calibration.json")
    ap.add_argument("--patient", required=True, help="JSON file of predictor values")
    args = ap.parse_args()

    model = joblib.load(args.model)
    cal = json.load(open(args.calib))
    a, b = cal["calibration_intercept"], cal["calibration_slope"]
    patient = json.load(open(args.patient))

    X = pd.DataFrame([{k: patient.get(k) for k in NUMERIC + CATEGORICAL}])
    p_raw = float(model.predict_proba(X)[:, 1][0])
    p_cal = float(apply_calibration(p_raw, a, b))

    print(f"Raw model probability     : {p_raw:.3f}")
    print(f"Recalibrated probability  : {p_cal:.3f}  <- predicted P(walk >=150 ft at 1 yr)")
    print("\nTop log-odds contributions (relative to model baseline):")
    for n, c in list(contributions(model, patient).items())[:10]:
        print(f"  {n:32s} {c:+.3f}")
    print("\nResearch use only; not for clinical decision-making.")


if __name__ == "__main__":
    main()
