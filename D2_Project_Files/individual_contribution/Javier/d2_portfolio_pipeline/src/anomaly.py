import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from .data import DIRECT, CONTINUOUS


def rank(s):
    return s.rank(method="average", pct=True) * 100


def score(x, cfg, seed):
    if len(x) < 30:
        raise ValueError("At least 30 complete observations required for anomaly analysis")
    x = x.loc[:, x.nunique().gt(1)]
    if x.shape[1] < 2:
        raise ValueError("At least two nonconstant features required")
    out = pd.DataFrame(index=x.index)
    cols = [c for c in x if c in CONTINUOUS]
    iq, md = {}, {}
    for c in cols:
        v = x[c]
        q1, q3 = v.quantile([0.25, 0.75])
        iqr = q3 - q1
        mad = (v - v.median()).abs().median()
        if iqr > 0:
            a = (q1 - v) / iqr
            b = (v - q3) / iqr
            iq[c] = pd.concat([a, b], axis=1).max(axis=1).clip(lower=0)
        if mad > 0:
            md[c] = 0.67448975 * (v - v.median()).abs() / mad
    stat = []
    for name, items, threshold in [("iqr", iq, cfg["iqr_multiplier"]), ("mad", md, cfg["mad_threshold"])]:
        if items:
            values = pd.DataFrame(items)
            out[f"{name}_outlier_count"] = values.gt(threshold).sum(axis=1)
            out[f"{name}_score"] = rank(values.max(axis=1))
            stat.append(f"{name}_score")
        else:
            out[f"{name}_outlier_count"] = np.nan
            out[f"{name}_score"] = np.nan
    z = RobustScaler().fit_transform(x)
    forest = IsolationForest(n_estimators=cfg["isolation_trees"], random_state=seed, n_jobs=1).fit(z)
    lof = LocalOutlierFactor(n_neighbors=min(cfg["lof_neighbors"], len(x)-1), n_jobs=1).fit(z)
    out["iforest_score"] = rank(pd.Series(-forest.score_samples(z), index=x.index))
    out["lof_score"] = rank(pd.Series(-lof.negative_outlier_factor_, index=x.index))
    components = [out.iforest_score, out.lof_score]
    if stat:
        components.append(out[stat].mean(axis=1))
    out["anomaly_score"] = pd.concat(components, axis=1).mean(axis=1)
    cutoff = out.anomaly_score.quantile(1-cfg["anomaly_fraction"])
    out["anomaly_flag"] = out.anomaly_score.ge(cutoff).astype(int)
    return out


def compare(a, b, label):
    common = a.index.intersection(b.index)
    aa, bb = a.loc[common], b.loc[common]
    left = set(aa.index[aa.anomaly_flag.eq(1)])
    right = set(bb.index[bb.anomaly_flag.eq(1)])
    union = left | right
    return {"experiment": label, "n": len(common), "spearman": spearmanr(aa.anomaly_score, bb.anomaly_score).statistic, "jaccard": len(left & right)/len(union) if union else np.nan, "baseline_flagged": len(left), "alternative_flagged": len(right)}


def run_anomaly(f, cfg):
    x = f[DIRECT].dropna()
    baseline = score(x, cfg, cfg["seed"])
    comparisons = []
    for label, extra in [("add_estimated_revenue", ["log_estimated_revenue"]), ("add_inferred_cve", ["log_inferred_cves", "inferred_cve_endpoint_rate"]), ("add_both", ["log_estimated_revenue", "log_inferred_cves", "inferred_cve_endpoint_rate"])]:
        alt_x = f[DIRECT + extra].dropna()
        if len(alt_x) >= 30:
            a = score(alt_x[DIRECT], cfg, cfg["seed"])
            b = score(alt_x, cfg, cfg["seed"])
            comparisons.append(compare(a, b, label))
    for frac in [0.05, 0.15]:
        other = baseline.copy()
        other["anomaly_flag"] = other.anomaly_score.ge(other.anomaly_score.quantile(1-frac)).astype(int)
        comparisons.append(compare(baseline, other, f"flag_fraction_{frac}"))
    rng = np.random.default_rng(cfg["seed"])
    observed = pd.Series(0, index=x.index, dtype=int)
    flagged = observed.copy()
    for i in range(cfg["stability_repeats"]):
        ids = rng.choice(x.index.to_numpy(), size=max(30, int(len(x)*cfg["subsample_fraction"])), replace=False)
        sub = score(x.loc[sorted(ids)], cfg, cfg["seed"]+i+1)
        observed.loc[sub.index] += 1
        flagged.loc[sub.index] += sub.anomaly_flag
        comparisons.append(compare(baseline, sub, f"subsample_{i+1:02d}"))
    baseline["anomaly_stability"] = flagged / observed.replace(0, np.nan)
    baseline["stability_repetitions"] = observed
    baseline["anomaly_feature_count"] = x.shape[1]
    return baseline.reindex(f.index), pd.DataFrame(comparisons)
