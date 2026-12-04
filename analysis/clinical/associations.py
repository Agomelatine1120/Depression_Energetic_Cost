"""Estimate the symptom and stimulation models in Figures 3 and 4."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

DOMAINS = {
    "Anxiety/somatization": [10, 11, 12, 13, 15, 17],
    "Retardation": [1, 7, 8, 14],
    "Cognitive disturbance": [2, 3, 9],
    "Sleep disturbance": [4, 5, 6],
    "Weight loss": [16],
}
PROTOCOLS = ("rTMS", "iTBS", "sham")


def read_table(path, numeric, categories):
    data = pd.read_csv(path, sep="\t", usecols=numeric + categories)
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data[numeric].to_numpy()).all() or data[categories].isna().any().any():
        raise ValueError("All specified numeric and categorical variables must be complete.")
    if not data.sex_male.isin([0, 1]).all():
        raise ValueError("Use the study's binary sex_male variable (0 or 1).")
    return data


def nuisance(frame, with_dataset=False):
    controls = frame[["age_years", "sex_male"]].to_numpy(dtype=float)
    if with_dataset:
        dataset = pd.get_dummies(frame.dataset, drop_first=True, dtype=float)
        controls = np.column_stack([controls, dataset])
    return controls - controls.mean(axis=0)


def validate_design(x):
    if np.linalg.matrix_rank(x) != x.shape[1] or len(x) <= x.shape[1]:
        raise ValueError("The specified model is rank deficient or has no residual degrees of freedom.")


def partial(x, y, controls):
    controls = sm.add_constant(controls, has_constant="add")
    validate_design(np.column_stack([controls, x]))
    xy = np.column_stack([x, y]).astype(float)
    residuals = xy - controls @ np.linalg.lstsq(controls, xy, rcond=None)[0]
    if np.any(residuals.std(axis=0) <= np.finfo(float).eps):
        raise ValueError("The residualized marker or outcome is constant.")
    r = np.corrcoef(residuals.T)[0, 1]
    df = len(x) - controls.shape[1] - 1
    if df <= 1 or abs(r) >= 1:
        raise ValueError("Degenerate correlation or insufficient records for a Fisher interval.")
    t = r * np.sqrt(df / (1 - r ** 2))
    ci = np.tanh(np.arctanh(r) + np.array([-1, 1]) * stats.norm.ppf(.975) / np.sqrt(df - 1))
    return dict(n=len(x), estimate=r, ci_low=ci[0], ci_high=ci[1], statistic="t",
                value=t, df=df, p=2 * stats.t.sf(abs(t), df))


def group_comparisons(y, group, levels, controls, pairs=True):
    cells = np.column_stack([group == level for level in levels])
    x = np.column_stack([cells, controls])
    validate_design(x)
    fit = sm.OLS(y, x).fit()
    weights = np.eye(x.shape[1])[:len(levels)]
    omnibus = fit.f_test(weights[:-1] - weights[-1])
    yield dict(contrast="omnibus", n=len(y), statistic="F", value=float(omnibus.fvalue),
               df_num=len(levels)-1, df=int(fit.df_resid), p=float(omnibus.pvalue))
    if pairs:
        for i, j in combinations(range(len(levels)), 2):
            test = fit.t_test(weights[i] - weights[j])
            lo, hi = test.conf_int().ravel()
            yield dict(contrast=f"{levels[i]} minus {levels[j]}", n=len(y),
                       n_a=int(cells[:, i].sum()), n_b=int(cells[:, j].sum()),
                       statistic="t", estimate=test.effect.item(), ci_low=lo, ci_high=hi,
                       value=test.tvalue.item(), df=int(fit.df_resid), p=test.pvalue.item())


def symptoms(path):
    item_names = [f"H{i}" for i in range(1, 18)]
    d = read_table(path, ["age_years", "sex_male", "cost_mean"] + item_names, ["dataset"])
    if (d[item_names] < 0).any().any() or ((d[item_names] % 1) != 0).any().any():
        raise ValueError("HDRS items must be nonnegative integer ratings.")
    total = d[item_names].sum(axis=1)
    cov = nuisance(d, with_dataset=True)
    yield dict(analysis="HDRS-17 total", **partial(d.cost_mean, total, cov))
    for name, items in DOMAINS.items():
        score = d[[f"H{i}" for i in items]].sum(axis=1)
        controls = np.column_stack([cov, total - score])
        yield dict(analysis=name, **partial(d.cost_mean, score, controls))
    relative = np.select([d.H8 > d.H9, d.H8 < d.H9], ["Retardation", "Agitation"], default="Equal")
    presence = np.select([(d.H8 > 0) & (d.H9 == 0), (d.H8 > 0) & (d.H9 > 0), d.H9 > 0],
                         ["Pure retardation", "Mixed", "Pure agitation"], default="Neither")
    for definition, group, levels in [
        ("H8 relative to H9", relative, ["Retardation", "Equal", "Agitation"]),
        ("Presence of H8 and H9", presence, ["Pure retardation", "Mixed", "Pure agitation", "Neither"]),
    ]:
        for row in group_comparisons(d.cost_mean, group, levels, nuisance(d)):
            yield dict(analysis=definition, **row)


def read_tms(path, associations=True):
    numeric = ["age_years", "sex_male", "hdrs17_pre", "hdrs17_post", "cost_pre_mean"]
    if associations:
        numeric += ["cost_post_mean", "target_fc_z"]
    d = read_table(path, numeric, ["protocol", "dataset"])
    if not d.protocol.isin(PROTOCOLS).all():
        raise ValueError(f"Use the three protocol labels {PROTOCOLS}.")
    if (d.hdrs17_pre <= 0).any() or (d.hdrs17_post < 0).any():
        raise ValueError("Baseline HDRS-17 must be positive and follow-up must be nonnegative.")
    d["improvement"] = 100 * (d.hdrs17_pre - d.hdrs17_post) / d.hdrs17_pre
    d["response"] = (2 * d.hdrs17_post <= d.hdrs17_pre).astype(int)
    return d


def stimulation(path):
    d = read_tms(path)
    delta = d.cost_post_mean - d.cost_pre_mean
    for protocol in PROTOCOLS:
        sel = d.protocol == protocol
        x = sm.add_constant(nuisance(d[sel]), has_constant="add")
        validate_design(x)
        fit = sm.OLS(delta[sel].to_numpy(), x).fit()
        lo, hi = fit.conf_int()[0]
        yield dict(analysis="post minus pre cost", group=protocol, n=int(sel.sum()),
                   estimate=fit.params[0], ci_low=lo, ci_high=hi, statistic="t",
                   value=fit.tvalues[0], df=int(fit.df_resid), p=fit.pvalues[0])
    for row in group_comparisons(delta, d.protocol, PROTOCOLS, nuisance(d), pairs=False):
        yield dict(analysis="between-protocol change", **row)
    for name in ("active", "sham", "rTMS", "iTBS"):
        group = d[d.protocol.ne("sham") if name == "active" else d.protocol.eq(name)]
        cov = nuisance(group, with_dataset=True)
        for marker in ("cost_pre_mean", "target_fc_z"):
            yield dict(analysis=marker + " versus percent improvement", group=name,
                       **partial(group[marker], group.improvement, cov))
        if name in ("active", "iTBS", "rTMS"):
            x = np.column_stack([np.ones(len(group)), group.response, cov])
            validate_design(x)
            y = group.cost_pre_mean.to_numpy()
            ols = sm.OLS(y, x).fit()
            fit = ols if name == "active" else ols.get_robustcov_results(cov_type="HC3", use_t=True)
            lo, hi = fit.conf_int()[1]
            # Only the pooled active-arm effect size uses covariate-adjusted costs.
            values = y - cov @ ols.params[2:] if name == "active" else y
            a, b = values[group.response == 1], values[group.response == 0]
            if min(len(a), len(b)) < 2:
                raise ValueError("At least two observations per response group are needed for Cohen's d.")
            pooled = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1))/(len(y)-2))
            yield dict(analysis="responder minus nonresponder", group=name, n=len(group),
                       estimate=fit.params[1], ci_low=lo, ci_high=hi, cohens_d=(a.mean()-b.mean()) / pooled,
                       statistic="t", value=fit.tvalues[1], df=int(fit.df_resid), p=fit.pvalues[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["symptoms", "tms"])
    parser.add_argument("input", help=(
        "TSV with age_years, sex_male and dataset. For symptoms, add cost_mean and H1 through H17. "
        "For tms, add protocol (rTMS, iTBS or sham), hdrs17_pre, hdrs17_post, "
        "cost_pre_mean, cost_post_mean and target_fc_z."
    ))
    parser.add_argument("output", help="New output TSV, aggregate estimates only")
    args = parser.parse_args()
    rows = symptoms(args.input) if args.analysis == "symptoms" else stimulation(args.input)
    pd.DataFrame(rows).to_csv(args.output, sep="\t", index=False, mode="x")
