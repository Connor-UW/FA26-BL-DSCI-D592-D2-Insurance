# Handoff and review checklist

## Contribution

This extension complements the existing data preparation and risk lenses with exploratory statistical diagnostics, outlier review, cross-lens analysis, economic weighting of shared technology exposure, and reproducible evidence. It does not implement a separate clustering platform or dashboard.

## Review order

1. Run the tests and execute the pipeline on the authorized input. Verify the manifest and review the measurement eligibility rules against the source dictionary.
2. Review the static research report and the aggregate sensitivity tables. Inspect individual anomaly explanations only in an authorized environment. The original 10% anomaly review rule is an exploratory threshold; changes in rank and flag membership are not measurements of predictive accuracy.
3. Inspect the feature-screening table before using the shortlist. It separates candidate variables from context fields and removes redundant candidates by configurable rank-correlation thresholds. These are research heuristics, not underwriting acceptance criteria.
4. Confirm whether the existing Mosaic feature schema already contains equivalent information. Establish a one-to-one join by `organization_id` with the sponsor's approved preprocessing output. Retain missing values and document units.
5. Obtain sponsor approval before sharing any generated outputs, including aggregates. Commit only source code, synthetic tests, configuration and documentation. Do not commit the proprietary source dataset or firm-level outputs.

## Interpretation of ablation

The original anomaly scores remain unchanged. The ablation reference uses a common LOF neighborhood chosen to handle identical rows across all reduced matrices. The original-versus-reference comparison isolates sensitivity to this neighborhood choice; each subsequent group removal uses the same eligible cohort and neighborhood. Rank correlation measures ordering; Jaccard measures intersection divided by union of flagged sets. Score differences are refitted-model sensitivities, not additive explanations, and can be negative. Ties can enlarge the flagged set.

## Scope limits and future work

No independent outcome labels, claims history or policy exposure values are available for predictive or actuarial validation. Employee and revenue estimates are proxies, and detected technology presence is not confirmed operational dependence. The data describe a matched cross-sectional book, not all supplied firms or all law firms. Future extensions require the sponsor's exact lens formulas and integration schema, additional scans for temporal analysis, validated outcomes for predictive testing, and policy/claims data for loss modeling. Consider advanced econometric diagnostics and nonlinear redundancy analysis after these prerequisites are clarified.
