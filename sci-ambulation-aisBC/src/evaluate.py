"""
evaluate.py — Reproduce overall and subgroup performance from out-of-fold (OOF)
predictions: AUROC, calibration-in-the-large (CITL), and calibration slope, with
bootstrap confidence intervals. This regenerates the numbers in the supplement
(eTable 6, race-free subgroup metrics; eTable 7, payer-missingness) and the
main-text fairness evaluation.

Expected input: a CSV with the outcome, the OOF probability, and the stratifying
columns. Column names default to those in the released analysis files but can be
overridden on the command line.

Usage:
    python evaluate.py --data path/to/dataset_with_oof.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration(y, p):
    """Calibration slope (free logit coefficient) and CITL (intercept, slope fixed at 1)."""
    y = np.asarray(y); lp = logit(np.asarray(p))
    slope = float(LogisticRegression(C=1e9, solver="lbfgs", fit_intercept=True, max_iter=1000)
                  .fit(lp.reshape(-1, 1), y).coef_[0, 0])
    citl = _citl_offset(y, lp)
    return citl, slope


def _citl_offset(y, lp, iters=100):
    """CITL = intercept a maximizing Bernoulli likelihood with linear predictor (a + lp)."""
    a = 0.0
    for _ in range(iters):
        eta = a + lp
        mu = 1 / (1 + np.exp(-eta))
        g = np.sum(y - mu)
        h = -np.sum(mu * (1 - mu))
        if abs(h) < 1e-12:
            break
        step = g / h
        a -= step
        if abs(step) < 1e-10:
            break
    return float(a)


def boot_ci(y, p, fn, n=2000, seed=20240601):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        try:
            vals.append(fn(y[b], p[b]))
        except Exception:
            continue
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def metrics_block(y, p):
    auc = roc_auc_score(y, p)
    citl, slope = calibration(pd.Series(y), np.asarray(p))
    auc_ci = boot_ci(y, p, lambda yy, pp: roc_auc_score(yy, pp))
    citl_ci = boot_ci(y, p, lambda yy, pp: _citl_offset(yy, logit(pp)))
    slope_ci = boot_ci(y, p, lambda yy, pp: float(
        LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(logit(pp).reshape(-1, 1), yy).coef_[0, 0]))
    return dict(n=len(y), events=int(np.sum(y)), auroc=auc, auroc_ci=auc_ci,
                citl=citl, citl_ci=citl_ci, slope=slope, slope_ci=slope_ci)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--outcome", default="BWlk150")
    ap.add_argument("--prob", default="p_oof")
    ap.add_argument("--strata", nargs="*",
                    default=["insurance", "race_ethnicity", "sex_group", "age_group"])
    args = ap.parse_args()

    df = pd.read_csv(args.data).dropna(subset=[args.outcome, args.prob])
    y, p = df[args.outcome].astype(int).values, df[args.prob].values

    print("== Overall ==")
    ov = metrics_block(y, p)
    print(f"  n={ov['n']} events={ov['events']}  AUROC={ov['auroc']:.3f} "
          f"({ov['auroc_ci'][0]:.3f}-{ov['auroc_ci'][1]:.3f})  "
          f"CITL={ov['citl']:.3f}  slope={ov['slope']:.3f}")

    rows = []
    for attr in args.strata:
        if attr not in df.columns:
            continue
        print(f"\n== {attr} ==")
        for g, sub in df.groupby(attr):
            if sub[args.outcome].nunique() < 2 or len(sub) < 20:
                continue
            mb = metrics_block(sub[args.outcome].astype(int).values, sub[args.prob].values)
            print(f"  {str(g):>16}: n={mb['n']:4d} AUROC={mb['auroc']:.3f} "
                  f"CITL={mb['citl']:+.2f} slope={mb['slope']:.2f}")
            rows.append(dict(attribute=attr, subgroup=g, **mb))
    pd.DataFrame(rows).to_csv("subgroup_metrics_reproduced.csv", index=False)
    print("\nWrote subgroup_metrics_reproduced.csv")


if __name__ == "__main__":
    main()
