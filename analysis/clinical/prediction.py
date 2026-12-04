"""Fit active-arm response models, bootstrap correction and cross-trial evaluation."""
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import statsmodels.api as sm

from associations import read_tms


def probabilities(x, y, x_test):
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000).fit(x, y)
    return model.predict_proba(x_test)[:, 1]


def performance(y, p):
    lp = logit(np.clip(p, 1e-8, 1-1e-8))
    slope = np.nan
    if np.ptp(lp) > 0:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return np.array([roc_auc_score(y, p), np.mean((y-p)**2), slope])


def corrected(x, y, repetitions, rng, auc_only=False):
    def metrics(yy, pp):
        return np.array([roc_auc_score(yy, pp)]) if auc_only else performance(yy, pp)

    apparent = metrics(y, probabilities(x, y, x))
    gaps = []
    for _ in range(repetitions):
        draw = rng.integers(0, len(y), len(y))
        events = int(y[draw].sum())
        if events < 3 or events == len(y) or (not auc_only and events > len(y)-3):
            continue
        p = probabilities(x[draw], y[draw], np.vstack([x[draw], x]))
        gaps.append(metrics(y[draw], p[:len(y)]) - metrics(y, p[len(y):]))
    if not gaps:
        raise ValueError("No usable bootstrap resamples; check sample size and event counts.")
    return apparent, apparent - np.nanmean(gaps, axis=0)


def cutoff_summary(y_fit, p_fit, y, p, drop_intermediate):
    fpr, tpr, cuts = roc_curve(y_fit, p_fit, drop_intermediate=drop_intermediate)
    finite = np.isfinite(cuts)
    cut = cuts[np.where(finite)[0][np.argmax((tpr-fpr)[finite])]]
    positive = p >= cut
    tp = int(np.sum(positive & (y == 1)))
    fn = int(np.sum(~positive & (y == 1)))
    fp = int(np.sum(positive & (y == 0)))
    tn = int(np.sum(~positive & (y == 0)))
    return dict(threshold=cut, tp=tp, fn=fn, fp=fp, tn=tn,
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                ppv=tp/(tp+fp) if tp+fp else np.nan, npv=tn/(tn+fn) if tn+fn else np.nan)


def likelihood_ratio(demo, expanded, y):
    reduced_fit = sm.Logit(y, sm.add_constant(demo, has_constant="add")).fit(disp=0)
    full_fit = sm.Logit(y, sm.add_constant(expanded, has_constant="add")).fit(disp=0)
    lr = 2 * (full_fit.llf - reduced_fit.llf)
    signed_z = np.sign(full_fit.params[-1]) * np.sqrt(max(lr, 0))
    return dict(analysis="added cost, signed-root likelihood-ratio test", LR=lr, beta=full_fit.params[-1],
                signed_z=signed_z, p_one_sided_lower_cost_predicts_response=stats.norm.cdf(signed_z))


def bootstrap_ci(y, pred, count, rng):
    values = []
    for _ in range(count):
        draw = rng.integers(0, len(y), len(y))
        if len(np.unique(y[draw])) == 2:
            values.append(roc_auc_score(y[draw], pred[draw]))
    if not values:
        raise ValueError("No two-class bootstrap sample in the held-out evaluation.")
    return np.percentile(values, [2.5, 97.5])


def run(args):
    all_rows = read_tms(args.input, associations=False)
    frame = all_rows[all_rows.protocol != "sham"]
    demo = frame[["age_years", "sex_male"]].to_numpy(float)
    cost = frame[["cost_pre_mean"]].to_numpy(float)
    expanded = np.column_stack([demo, cost])
    y = frame.response.to_numpy(int)
    sites = np.where(frame.dataset.eq(args.first_trial), "first trial", "other trials")
    if frame.dataset.nunique() != 3 or not np.any(sites == "first trial"):
        raise ValueError("Specify one trial against the other two in the active cohort.")
    if any(len(np.unique(y[sites == s])) != 2 for s in np.unique(sites)):
        raise ValueError("Each trial group needs responders and nonresponders.")
    yield dict(n=len(y), **likelihood_ratio(demo, expanded, y))
    # Use the same bootstrap draws for both models.
    for label, x in [("age and sex", demo), ("age, sex and cost", expanded)]:
        app, adj = corrected(x, y, args.bootstrap, np.random.default_rng(20261118), auc_only=True)
        yield dict(analysis="nested models", model=label, n=len(y), metric="AUC",
                   apparent=app[0], corrected=adj[0])

    rng = np.random.default_rng(20261117)
    app, adj = corrected(cost, y, args.bootstrap, rng)
    outer = []
    for _ in range(args.outer):
        draw = rng.integers(0, len(y), len(y))
        if y[draw].sum() < 5 or np.unique(y[draw]).size < 2:
            continue
        _, inner_adj = corrected(cost[draw], y[draw], args.inner, rng)
        outer.append(inner_adj)
    if args.outer and not outer:
        raise ValueError("No usable outer bootstrap samples.")
    ci = np.nanpercentile(outer, [2.5, 97.5], axis=0) if outer else np.full((2, 3), np.nan)
    for i, metric in enumerate(["AUC", "Brier", "calibration slope"]):
        yield dict(analysis="bootstrap validation", model="cost", n=len(y), metric=metric,
                   apparent=app[i], corrected=adj[i], ci_low=ci[0,i], ci_high=ci[1,i])

    fitted = sm.Logit(y, sm.add_constant(cost, has_constant="add")).fit(disp=0)
    p = fitted.predict(sm.add_constant(cost, has_constant="add"))
    yield dict(analysis="apparent Youden threshold", model="cost", n=len(y),
               observed_response_rate=y.mean(), null_brier=y.mean()*(1-y.mean()),
               **cutoff_summary(y, p, y, p, True))

    for train in ("first trial", "other trials"):
        tr = sites == train
        te = ~tr
        for model, x in [("age and sex", demo), ("cost", cost)]:
            pred = probabilities(x[tr], y[tr], x[te])
            auc, brier, slope = performance(y[te], pred)
            lo, hi = bootstrap_ci(y[te], pred, args.test_bootstrap, rng)
            yield dict(analysis="held-out trial", train=train, model=model, n=int(te.sum()),
                       metric="AUC", estimate=auc, ci_low=lo, ci_high=hi,
                       brier=brier, null_brier=y[te].mean()*(1-y[te].mean()), calibration_slope=slope)
        train_design = sm.add_constant(cost[tr], has_constant="add")
        fit = sm.Logit(y[tr], train_design).fit(disp=0)
        p_train = fit.predict(train_design)
        p_test = fit.predict(sm.add_constant(cost[te], has_constant="add"))
        yield dict(analysis="held-out Youden threshold", train=train, model="cost", n=int(te.sum()),
                   **cutoff_summary(y[tr], p_train, y[te], p_test, False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "The study used a pooled imaging ROI. One participant had records in both trial groups."
    ))
    parser.add_argument("input", help="TSV with age_years, sex_male, dataset, protocol, hdrs17_pre, hdrs17_post and cost_pre_mean")
    parser.add_argument("output", help="New output TSV, aggregate estimates only")
    parser.add_argument("--first-trial", required=True, help="Dataset label for the MDD2 trial")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--outer", type=int, default=200, help="Outer bootstraps for cost-only intervals")
    parser.add_argument("--inner", type=int, default=200)
    parser.add_argument("--test-bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if min(args.bootstrap, args.inner, args.test_bootstrap) < 1 or args.outer < 0:
        parser.error("Resample counts must be positive; outer may be zero to skip the nested interval.")
    pd.DataFrame(run(args)).to_csv(args.output, sep="\t", index=False, mode="x")
