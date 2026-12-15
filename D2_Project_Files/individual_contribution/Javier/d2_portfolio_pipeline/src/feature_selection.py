import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .data import LENSES


CANDIDATES = {
    "scan_coverage": "quality_context",
    "privacy_coverage": "quality_context",
    "anomaly_score": "review_candidate",
    "anomaly_stability": "review_context",
    "hidden_accumulation_flag": "lens_derived_review_rule",
    "hidden_accumulation_high_severity_flag": "lens_derived_review_rule",
    "technology_overlap_score": "shared_exposure_candidate",
    "shared_firm_count": "shared_exposure_candidate",
    "shared_peer_mean_severity": "shared_exposure_candidate",
    "shared_peer_employee_share": "shared_exposure_candidate"
}


def shared_employee_exposure(d):
    from .data import boolean, nonnegative
    flags = sorted(c for c in d if c.startswith("cat_flag_"))
    b = d[flags].apply(boolean).dropna()
    a = b.to_numpy(dtype=int)
    shared = (a @ a.T)>0
    np.fill_diagonal(shared,False)
    w = nonnegative(d.list_employee_count).reindex(b.index).to_numpy(dtype=float)
    valid = np.isfinite(w)
    total = np.nansum(w)-np.where(valid,w,0)
    covered = shared @ valid.astype(int)
    numerator = shared @ np.nan_to_num(w)
    share = np.divide(numerator,total,out=np.full(len(b),np.nan),where=(total>0)&(covered==shared.sum(axis=1)))
    return pd.Series(share,index=b.index,name="shared_peer_employee_share").reindex(d.index)


def screen_features(d, enriched, cfg):
    lenses = d[LENSES].apply(pd.to_numeric,errors="coerce")
    rows=[]
    for c in enriched:
        s = enriched[c]
        coverage = s.notna().mean()
        correlations = {}
        for lens in LENSES:
            p = pd.concat([s,lenses[lens]],axis=1).dropna()
            correlations[lens] = spearmanr(p.iloc[:,0],p.iloc[:,1]).statistic if len(p)>=3 and p.nunique().min()>1 else np.nan
        max_corr = max((abs(v) for v in correlations.values() if np.isfinite(v)),default=np.nan)
        role = CANDIDATES.get(c,"supporting_diagnostic")
        if c=="shared_peer_share":
            decision, reason = "exclude", "deterministic rescaling of shared_firm_count"
        elif s.nunique()<=1:
            decision, reason = "exclude", "constant or empty"
        elif c not in CANDIDATES:
            decision, reason = "diagnostic_only", "supporting field retained in full sidecar"
        elif coverage<cfg["selection_min_coverage"]:
            decision, reason = "defer", "below configured coverage threshold"
        elif role in {"quality_context","review_context","lens_derived_review_rule"}:
            decision, reason = "context_only", "not an independent risk feature"
        elif np.isfinite(max_corr) and max_corr>=cfg["selection_max_lens_correlation"]:
            decision, reason = "defer", "high monotonic overlap with existing lens"
        else:
            decision, reason = "candidate", "exploratory screening passed; sponsor and outcome validation pending"
        rows.append({"feature":c,"role":role,"coverage":coverage,"distinct_values":s.nunique(),**{f"spearman_{k}":v for k,v in correlations.items()},"max_abs_lens_spearman":max_corr,"decision":decision,"reason":reason})
    table=pd.DataFrame(rows)
    retained = []
    for c in ["anomaly_score","shared_peer_employee_share","shared_peer_mean_severity","technology_overlap_score","shared_firm_count"]:
        idx = table.index[table.feature.eq(c) & table.decision.eq("candidate")]
        if len(idx)==0:
            continue
        overlaps = []
        for previous in retained:
            pair = enriched[[c,previous]].dropna()
            r = spearmanr(pair[c],pair[previous]).statistic if len(pair)>=3 and pair.nunique().min()>1 else np.nan
            if np.isfinite(r) and abs(r)>=cfg["selection_max_candidate_correlation"]:
                overlaps.append((previous,r))
        if overlaps:
            table.loc[idx,"decision"] = "defer"
            table.loc[idx,"reason"] = "; ".join(f"overlap with {name}: Spearman {r:.3f}" for name,r in overlaps)
        else:
            retained.append(c)
    selected=table.loc[table.decision.isin(["candidate","context_only"]),"feature"].tolist()
    return table,enriched[selected]
