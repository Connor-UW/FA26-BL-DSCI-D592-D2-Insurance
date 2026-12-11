import numpy as np
import pandas as pd
from .anomaly import score, compare
from .data import DIRECT, CONTINUOUS


def explain_and_ablate(features, anomalies, cfg):
    x = features[DIRECT].dropna()
    original = anomalies.loc[x.index].copy()
    groups = {"surface_size": ["log_endpoints"], "web_protection": ["unprotected_rate"], "scan_findings": ["log_medium_findings", "log_low_findings"], "remote_service_exposure": ["rdp_detected", "smb_detected"]}
    subsets = [x, *[x.drop(columns=v) for v in groups.values()], *[x.drop(columns=c) for c in DIRECT]]
    max_duplicates = max(int(frame.value_counts().max()) for frame in subsets)
    neighbors = min(len(x)-1,max(cfg["lof_neighbors"],max_duplicates+1))
    reference_cfg = {**cfg,"lof_neighbors":neighbors}
    baseline = score(x,reference_cfg,cfg["seed"])
    sensitivity = compare(original,baseline,"lof_neighbors_reference_vs_original")
    sensitivity.update(removed_features="",remaining_features=x.shape[1],mean_absolute_score_change=(original.anomaly_score-baseline.anomaly_score).abs().mean(),lof_neighbors=neighbors,max_identical_rows=max_duplicates,reference_lof_neighbors=cfg["lof_neighbors"])
    results, changes = [sensitivity], {}
    for name, removed in groups.items():
        alt = score(x.drop(columns=removed), reference_cfg, cfg["seed"])
        row = compare(baseline, alt, "remove_" + name)
        row.update(removed_features=";".join(removed), remaining_features=x.shape[1]-len(removed),lof_neighbors=neighbors,max_identical_rows=int(x.drop(columns=removed).value_counts().max()),reference_lof_neighbors=neighbors, mean_absolute_score_change=(baseline.anomaly_score-alt.anomaly_score).abs().mean())
        results.append(row)
    for feature in DIRECT:
        alt = score(x.drop(columns=feature), reference_cfg, cfg["seed"])
        changes[feature] = baseline.anomaly_score - alt.anomaly_score
    delta = pd.DataFrame(changes)
    flagged = original.index[original.anomaly_flag.eq(1)]
    rows = []
    for feature in DIRECT:
        v = x[feature]
        median = v.median()
        mad = (v-median).abs().median()
        percentile = v.rank(method="average", pct=True)*100
        for key in flagged:
            rows.append({"organization_id": key, "feature": feature, "observed_value": v.loc[key], "cohort_median": median, "cohort_percentile": percentile.loc[key], "modified_z": 0.67448975*(v.loc[key]-median)/mad if feature in CONTINUOUS and mad>0 else np.nan, "binary_prevalence": v.mean() if feature not in CONTINUOUS else np.nan, "original_anomaly_score": original.loc[key,"anomaly_score"], "ablation_reference_score": baseline.loc[key,"anomaly_score"], "reference_lof_neighbors": neighbors, "score_drop_when_feature_removed": delta.loc[key,feature]})
    detail = pd.DataFrame(rows).sort_values(["organization_id","score_drop_when_feature_removed","feature"],ascending=[True,False,True])
    detail["rank_within_firm"] = detail.groupby("organization_id").cumcount()+1
    summaries = detail.groupby("feature",sort=True).agg(flagged_firms=("organization_id","size"),median_score_drop=("score_drop_when_feature_removed","median"),positive_score_drop_share=("score_drop_when_feature_removed",lambda s:s.gt(0).mean())).reset_index()
    top = detail[detail.rank_within_firm.eq(1) & detail.score_drop_when_feature_removed.gt(0)].feature.value_counts()
    summaries["top_positive_driver_count"] = summaries.feature.map(top).fillna(0).astype(int)
    return detail, summaries, pd.DataFrame(results)
