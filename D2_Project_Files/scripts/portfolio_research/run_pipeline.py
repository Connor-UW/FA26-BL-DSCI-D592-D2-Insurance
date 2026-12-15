import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import pandas as pd
from src.data import load_data, audit, engineer
from src.anomaly import run_anomaly
from src.risk import cross_lens, accumulation
from src.econometrics import run_models
from src.explainability import explain_and_ablate
from src.economic_concentration import economic_concentration
from src.feature_selection import screen_features, shared_employee_exposure


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", default=root/"outputs", type=Path)
    parser.add_argument("--config", default=root/"config.json", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if not 0<cfg["anomaly_fraction"]<1 or not 0<cfg["subsample_fraction"]<1 or not 0<=cfg["low_lens"]<cfg["high_lens"]<=100 or cfg["stability_repeats"]<1 or cfg["permutations"]<1:
        raise ValueError("Invalid configuration")
    if not all(0 < cfg[k] <= 1 for k in ["selection_min_coverage","selection_max_lens_correlation","selection_max_candidate_correlation"]):
        raise ValueError("Invalid feature screening configuration")
    d = load_data(args.input)
    columns, quality, coverage, missing_patterns = audit(d)
    features = engineer(d)
    anomalies, stability = run_anomaly(features,cfg)
    lens_flags, correlations, profiles, tests, permutation = cross_lens(d,cfg)
    network, providers, scenarios, coexposure, hhi, redundancy = accumulation(d,cfg)
    coefficients, diagnostics = run_models(d,features,quality)
    enriched = pd.concat([quality,features,anomalies,lens_flags,network],axis=1)
    enriched = pd.concat([enriched, shared_employee_exposure(d)],axis=1)
    explanations, explanation_summary, ablation = explain_and_ablate(features,anomalies,cfg)
    economic = economic_concentration(d,scenarios)
    selection, selected = screen_features(d,enriched,cfg)
    if not enriched.index.equals(d.index) or not enriched.columns.is_unique:
        raise RuntimeError("Output join validation failed")
    descriptive = features.describe(percentiles=[.05,.25,.5,.75,.95]).T.reset_index(names="feature")
    tables = {"descriptive_statistics":descriptive,"column_audit":columns,"measurement_coverage":coverage,"missingness_patterns":missing_patterns,"anomaly_robustness":stability,"lens_correlations":correlations,"cross_lens_profiles":profiles,"cross_lens_tests":tests,"cross_lens_permutation":permutation,"provider_exposure":providers,"scenario_results":scenarios,"technology_coexposure":coexposure,"concentration_metrics":hhi,"feature_redundancy":redundancy,"econometric_results":coefficients,"econometric_diagnostics":diagnostics}
    tables.update(anomaly_explanation_summary=explanation_summary,group_ablation=ablation,economic_concentration=economic,feature_selection=selection)
    out = args.output
    private = out/"private"
    aggregate = out/"aggregate"
    private.mkdir(parents=True,exist_ok=True)
    aggregate.mkdir(parents=True,exist_ok=True)
    enriched.to_csv(private/"enriched_features.csv",float_format="%.10g",index_label="organization_id")
    explanations.to_csv(private/"anomaly_explanations.csv",index=False,float_format="%.10g")
    selected.to_csv(private/"selected_features.csv",float_format="%.10g",index_label="organization_id")
    for name,table in tables.items():
        table.to_csv(aggregate/f"{name}.csv",index=False,float_format="%.10g")
    summary = {"firms":len(d),"input_columns":d.shape[1]+1,"constant_or_empty_columns":int(columns.constant_or_empty.sum()),"eligible_scans":int(quality.scan_eligible.sum()),"complete_privacy_scans":int(quality.privacy_complete.sum()),"anomaly_eligible":int(anomalies.anomaly_score.notna().sum()),"anomaly_flagged":int(anomalies.anomaly_flag.sum()),"new_columns":enriched.shape[1],"shortlisted_columns":selected.shape[1],"candidate_columns":int(selection.decision.eq("candidate").sum())}
    manifest = {"input_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest(),"config":cfg,"python":sys.version.split()[0],"dependencies":{p:importlib.metadata.version(p) for p in ["pandas","numpy","scipy","statsmodels","scikit-learn"]},"summary":summary,"output_sha256":{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted([*[aggregate/f"{name}.csv" for name in tables],private/"enriched_features.csv",private/"anomaly_explanations.csv",private/"selected_features.csv"])}}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    sections = [("Descriptive statistics",descriptive),("Data coverage",coverage),("Missingness patterns",missing_patterns),("Cross-lens correlations",correlations),("Cross-lens profiles",profiles),("Conditional exposure tests",tests),("Permutation test",permutation),("Single technology exposure",providers),("Joint technology scenarios",scenarios[scenarios.scenario_size.eq(2)].head(10)),("Anomaly robustness",stability),("Econometric estimates",coefficients),("Model diagnostics",diagnostics),("Redundancy with existing lenses",redundancy)]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Portfolio research</title><style>body{font:16px system-ui;max-width:1150px;margin:40px auto;padding:0 20px;color:#202b38}table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ddd;padding:6px;text-align:right}th{background:#e8edf2}h2{margin-top:36px}section{overflow:auto}</style><h1>Cyber Risk Portfolio Intelligence</h1><p>Exploratory research; not an actuarial loss model or a validated underwriting decision rule.</p><h2>Run summary</h2>',pd.Series(summary,name="value").to_frame().to_html(),'<p>Scan eligibility requires a valid timestamp and positive matching endpoint counts. Anomaly scores represent relative atypicality within the eligible cohort; the flag is a configurable review threshold. Technology flags indicate detections, not confirmed operational dependency. Estimated revenue is a low-confidence exposure proxy. Associations are noncausal; p-values are exploratory. Aggregates remain subject to sponsor disclosure approval.</p>']
    largest = providers.iloc[0]
    test = permutation.iloc[0]
    subsamples = stability[stability.experiment.str.startswith("subsample_")]
    html.extend(["<h2>Key findings</h2>",f"<p>{summary['anomaly_flagged']} of {summary['anomaly_eligible']} eligible firms were flagged by the configured anomaly rule. This is a review threshold, not estimated anomaly prevalence. Median rank agreement across subsamples: {subsamples.spearman.median():.3f}; median flag Jaccard: {subsamples.jaccard.median():.3f}.</p>",f"<p>The most frequently detected technology was {largest.scenario}, present at {int(largest.detected_firms)} of {int(largest.eligible_firms)} firms ({largest.firm_share:.1%}). This is detected presence, not a confirmed outage impact.</p>",f"<p>The low-CVE/high-CAT/high-severity combination occurs {int(test.observed)} times; the mutual-independence permutation benchmark averages {test.null_mean:.2f} (upper-tail p={test.upper_tail_p:.3f}). The combination may warrant review but these results do not establish excess co-occurrence or incremental predictive value.</p>","<p>Network features reuse existing CAT flags and may be redundant. Examine the redundancy table before integrating any new column. Shared firm count and shared peer share are rescalings of the same quantity and should not both enter Mosaic. The primary anomaly model excludes existing lenses, inferred CVEs, and estimated revenue; additions are sensitivity checks.</p>"])
    singles = economic[(economic.weight_basis.eq("employees")) & ~economic.scenario.str.contains(" + ",regex=False)].sort_values("concentration_multiplier",ascending=False)
    best = singles.iloc[0]
    lowest = ablation[ablation.experiment.str.startswith("remove_")].sort_values("jaccard").iloc[0]
    html.extend([f"<p><strong>Economic concentration:</strong> {best.scenario} has an employee concentration multiplier of {best.concentration_multiplier:.2f}; after removing its largest exposed firm from the portfolio it is {best.multiplier_excluding_largest_exposed:.2f}. Employee counts are estimates, not insured values.</p>",f"<p><strong>Group ablation:</strong> {lowest.experiment} produced the lowest flag overlap (Jaccard {lowest.jaccard:.3f}) on a fixed eligible cohort. This measures model sensitivity, not accuracy or causal importance.</p>",f"<p><strong>Feature screening:</strong> {summary['candidate_columns']} candidate features and {summary['shortlisted_columns']-summary['candidate_columns']} context fields passed the configured screening rules. This shortlist is not a validated Mosaic schema; correlations do not establish incremental predictive value.</p>","<p>Firm-level explanations use score changes after refitting without one feature, not SHAP or additive causal attribution. Positive score drops identify sensitivity to feature inclusion; negative values are retained. The ablation reference uses a common LOF neighborhood large enough to exceed duplicate multiplicity across the reduced feature matrices; its agreement with the original model is reported separately. All firm-level outputs remain private.</p>"])
    sections.extend([("Grouped feature ablation",ablation),("Aggregate anomaly explanations",explanation_summary),("Economic concentration: single technology",singles),("Candidate feature screening",selection)])
    for title,table in sections:
        html.extend([f"<section><h2>{title}</h2>",table.to_html(index=False,float_format=lambda x:f"{x:.5g}"),"</section>"])
    html.append("</html>")
    (out/"research_report.html").write_text("\n".join(html),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
