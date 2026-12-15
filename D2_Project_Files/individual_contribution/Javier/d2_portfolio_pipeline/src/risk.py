from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, fisher_exact
from statsmodels.stats.multitest import multipletests
from .data import LENSES, boolean, nonnegative


def cross_lens(d, cfg):
    x = d[LENSES].apply(pd.to_numeric, errors="coerce")
    x = x.where(x.ge(0) & x.le(100))
    rows = []
    for a, b in combinations(LENSES, 2):
        pair = x[[a,b]].dropna()
        sp = spearmanr(pair[a], pair[b])
        kt = kendalltau(pair[a], pair[b])
        rows.append({"lens_a": a, "lens_b": b, "n": len(pair), "spearman": sp.statistic, "spearman_p": sp.pvalue, "kendall": kt.statistic, "kendall_p": kt.pvalue})
    correlations = pd.DataFrame(rows)
    for c in ["spearman_p", "kendall_p"]:
        correlations[c+"_fdr"] = multipletests(correlations[c], method="fdr_bh")[1]
    lo, hi = cfg["low_lens"], cfg["high_lens"]
    pair = x[["lens_cve", "lens_cat"]].dropna()
    triple = x.dropna()
    out = pd.DataFrame(index=x.index)
    out["hidden_accumulation_flag"] = (pair.lens_cve.le(lo) & pair.lens_cat.ge(hi)).astype(int)
    out["high_cve_high_cat_flag"] = (pair.lens_cve.ge(hi) & pair.lens_cat.ge(hi)).astype(int)
    out["hidden_accumulation_high_severity_flag"] = (triple.lens_cve.le(lo) & triple.lens_cat.ge(hi) & triple.lens_severity.ge(hi)).astype(int)
    out["all_high_flag"] = (triple.ge(hi).all(axis=1)).astype(int)
    profile = pd.DataFrame({"profile": out.columns, "count": out.sum().astype(int).values, "eligible": out.notna().sum().values})
    profile["share"] = profile["count"] / profile.eligible
    tests = []
    for label, condition in [("low_cve", pair.lens_cve.le(lo)), ("high_cve", pair.lens_cve.ge(hi))]:
        target = pair.lens_cat.ge(hi)
        tab = pd.crosstab(condition, target).reindex(index=[True, False], columns=[True, False], fill_value=0)
        odds, p = fisher_exact(tab.to_numpy())
        tests.append({"condition": label, "n": len(pair), "condition_n": int(condition.sum()), "joint_count": int((condition & target).sum()), "conditional_high_cat_share": target[condition].mean(), "overall_high_cat_share": target.mean(), "odds_ratio": odds, "fisher_p": p})
    tests = pd.DataFrame(tests)
    tests["fisher_p_fdr"] = multipletests(tests.fisher_p, method="fdr_bh")[1]
    rng = np.random.default_rng(cfg["seed"])
    obs = int((triple.lens_cve.le(lo) & triple.lens_cat.ge(hi) & triple.lens_severity.ge(hi)).sum())
    a = triple.lens_cve.le(lo).to_numpy()
    b = triple.lens_cat.ge(hi).to_numpy()
    c = triple.lens_severity.ge(hi).to_numpy()
    null = np.array([(a & rng.permutation(b) & rng.permutation(c)).sum() for _ in range(cfg["permutations"])])
    permutation = pd.DataFrame([{"profile": "low_cve_high_cat_high_severity", "n": len(triple), "observed": obs, "null_mean": null.mean(), "upper_tail_p": (1+(null>=obs).sum())/(1+len(null)), "permutations": len(null)}])
    return out, correlations, profile, tests, permutation


def accumulation(d, cfg):
    flags = sorted(c for c in d if c.startswith("cat_flag_"))
    raw = d[flags].apply(boolean)
    complete = raw.dropna()
    if complete.empty:
        raise ValueError("No firms with complete CAT flags")
    b = complete.to_numpy(dtype=int)
    n = len(complete)
    overlap = b @ b.T
    degree = b.sum(axis=1)
    union = degree[:,None] + degree[None,:] - overlap
    j = np.divide(overlap, union, out=np.full(union.shape, np.nan), where=union>0)
    np.fill_diagonal(j, np.nan)
    j[degree==0, :] = np.nan
    valid = np.isfinite(j).sum(axis=1)
    mean_j = np.divide(np.nansum(j, axis=1), valid, out=np.full(n, np.nan), where=valid>0)
    shared = overlap > 0
    np.fill_diagonal(shared, False)
    head = nonnegative(d.list_employee_count).reindex(complete.index)
    revenue = nonnegative(d.list_annual_revenue_usd).reindex(complete.index)
    severity = nonnegative(d.lens_severity).reindex(complete.index)
    out = pd.DataFrame(index=complete.index)
    out["technology_overlap_score"] = mean_j
    out["shared_firm_count"] = shared.sum(axis=1)
    out["shared_peer_share"] = shared.sum(axis=1)/max(n-1,1)
    sev = severity.to_numpy()
    denom = shared @ np.isfinite(sev).astype(int)
    out["shared_peer_mean_severity"] = np.divide(shared @ np.nan_to_num(sev), denom, out=np.full(n,np.nan), where=denom>0)
    out["detected_technology_count"] = degree
    pair_counts = b.T @ b
    coexposure = pd.DataFrame(pair_counts, index=flags, columns=flags).rename_axis("technology").reset_index()
    scenarios = []
    for k in [1,2]:
        for selected in combinations(range(len(flags)), k):
            mask = (b[:,list(selected)]>0).any(axis=1)
            row = {"scenario": " + ".join(flags[i].removeprefix("cat_flag_") for i in selected), "scenario_size": k, "eligible_firms": n, "detected_firms": int(mask.sum()), "firm_share": mask.mean()}
            for label, weights in [("employee",head),("estimated_revenue",revenue)]:
                row[f"{label}_coverage"] = weights.notna().mean()
                row[f"{label}_share"] = weights[mask].sum()/weights.sum() if weights.sum()>0 else np.nan
            row["high_severity_firms"] = int((mask & severity.ge(cfg["high_lens"]).to_numpy()).sum())
            row["high_severity_eligible"] = int(severity.notna().sum())
            scenarios.append(row)
    scenarios = pd.DataFrame(scenarios).sort_values(["scenario_size","firm_share","scenario"],ascending=[True,False,True])
    providers = scenarios[scenarios.scenario_size.eq(1)].copy()
    shares = degree.sum()
    normalized = b.sum(axis=0)/shares if shares else np.full(len(flags),np.nan)
    hhi = pd.DataFrame([{"metric":"normalized_detection_share_hhi","value":np.sum(normalized**2),"eligible_firms":n,"total_detections":shares}])
    redundancy = []
    for c in out:
        for lens in LENSES:
            pair = pd.concat([out[c],d[lens]],axis=1).dropna()
            redundancy.append({"feature":c,"lens":lens,"n":len(pair),"spearman":spearmanr(pair.iloc[:,0],pair.iloc[:,1]).statistic if len(pair)>2 and pair.nunique().min()>1 else np.nan})
    return out.reindex(d.index), providers, scenarios, coexposure, hhi, pd.DataFrame(redundancy)
