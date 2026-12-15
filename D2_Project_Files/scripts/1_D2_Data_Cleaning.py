# If pandas is missing, run the following line in your terminal:
# python -m pip install pandas
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, platform, shutil
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value.to_string() if hasattr(value, "to_string") else value)

base = Path(__file__).resolve().parent.parent
INPUT_PATH = base / "full.csv"  # Change this if your CSV is elsewhere.
OUTPUT_ROOT = base / "cleaning_outputs"
assert INPUT_PATH.is_file(), f"File not found: {INPUT_PATH.resolve()}"
source_hash = hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()
with INPUT_PATH.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    assert len(header) == len(set(header)), "Duplicate CSV headers: resolve before cleaning."
    assert all(len(row) == len(header) for row in reader), "Unequal CSV row widths: inspect input."
raw = pd.read_csv(INPUT_PATH, dtype="string", keep_default_na=False, encoding="utf-8-sig")
print(f"Loaded {len(raw):,} rows and {len(raw.columns):,} columns")
# No automatic NA-token inference: literal NA, NULL, etc. remain text.

EXPECTED_COLUMNS = ['list_company_name', 'org_name', 'domain', 'website_url', 'hq_country', 'hq_city', 'hq_state_region', 'organization_id', 'industry', 'naics_code', 'naics_title', 'industry_description', 'list_employee_count', 'list_annual_revenue_usd', 'list_revenue_band', 'linkedin_url', 'enriched_city', 'enriched_state', 'enriched_country', 'business_maturity_score', 'digital_presence_score', 'org_summary_quality', 'enrichment_completeness', 'dq_percent', 'pages_crawled', 'pages_discovered', 'social_profile_count', 'logo_found', 'drs_revenue_band', 'has_prior_claims', 'loss_claim_count_5yr', 'loss_total_incurred_3yr', 'website_technology_count', 'hosting_technologies', 'detected_technologies', 'web_servers', 'cdn_detected', 'cdn_provider', 'cloud_provider', 'waf_detected', 'mx_provider', 'spf_record', 'dkim_selectors', 'dmarc_policy', 'ssl_certificate_count', 'domain_registrar', 'domain_registered', 'domain_expires', 'domain_age_days', 'registrant_privacy', 'domain_discovery_status', 'url_discovery_method', 'url_discovery_confidence', 'digital_risk_score', 'cyber_subscore', 'digital_asset_subscore', 'threat_scanned_at', 'total_endpoints_scanned', 'endpoint_count', 'endpoints_with_cves', 'distinct_cve_count', 'cve_list', 'internetdb_cve_count', 'high_epss_cve_count', 'cisa_kev_count', 'ransomware_associated_cve_count', 'has_weaponized_exploits', 'critical_vulnerability_count', 'high_vulnerability_count', 'medium_vulnerability_count', 'low_vulnerability_count', 'misconfiguration_critical', 'misconfiguration_high', 'misconfiguration_medium', 'vulnerable_software_critical', 'vulnerable_software_high', 'exposed_systems_critical', 'exposed_systems_high', 'exposed_systems_info', 'encryption_weakness_high', 'information_leakage_high', 'total_dangerous_ports', 'rdp_exposed_count', 'smb_exposed_count', 'unprotected_web_endpoint_count', 'shadow_it_endpoint_count', 'spamhaus_listed_count', 'greynoise_malicious_count', 'breach_count', 'credential_exposure_count', 'median_days_unpatched', 'patching_cadence_grade', 'risk_flags_count', 'domain_risk_flags', 'privacy_subscore', 'privacy_status', 'privacy_pages_scanned', 'third_party_trackers', 'cookies', 'canvas_fingerprinters', 'session_recorders', 'key_logging', 'fb_pixel_events', 'sanctions_status', 'sanctions_checked', 'has_practice_data', 'practice_area_count', 'full_service', 'pa_medical_malpractice', 'pa_workers_compensation', 'pa_social_security_disability', 'pa_personal_injury', 'pa_criminal_defense', 'pa_family_law', 'pa_estate_planning_probate', 'pa_bankruptcy_debt', 'pa_immigration', 'pa_intellectual_property', 'pa_employment_labor', 'pa_real_estate', 'pa_construction', 'pa_tax', 'pa_corporate_business', 'pa_government_municipal', 'pa_banking_finance', 'pa_insurance', 'pa_healthcare', 'pa_environmental_energy', 'pa_appellate', 'pa_litigation_disputes', 'lens_cve', 'lens_severity', 'lens_cat', 'cve_composite', 'severity_composite', 'cat_composite', 'cat_shared_flag_count', 'cat_shared_prevalence_sum', 'cat_hq_state_share', 'cat_naics_sector_share', 'cat_flag_m365', 'cat_flag_google_workspace', 'cat_flag_mimecast', 'cat_flag_cloudflare', 'cat_flag_aws', 'cat_flag_gcp', 'cat_flag_wp_engine', 'cat_flag_wordpress', 'cat_flag_nginx', 'cat_flag_apache', 'cat_flag_litespeed', 'cat_flag_windows_iis', 'cat_flag_godaddy', 'cat_flag_network_solutions']
BOOLEAN_COLUMNS = ['logo_found', 'has_prior_claims', 'cdn_detected', 'waf_detected', 'registrant_privacy', 'has_weaponized_exploits', 'sanctions_checked', 'has_practice_data', 'full_service', 'pa_medical_malpractice', 'pa_workers_compensation', 'pa_social_security_disability', 'pa_personal_injury', 'pa_criminal_defense', 'pa_family_law', 'pa_estate_planning_probate', 'pa_bankruptcy_debt', 'pa_immigration', 'pa_intellectual_property', 'pa_employment_labor', 'pa_real_estate', 'pa_construction', 'pa_tax', 'pa_corporate_business', 'pa_government_municipal', 'pa_banking_finance', 'pa_insurance', 'pa_healthcare', 'pa_environmental_energy', 'pa_appellate', 'pa_litigation_disputes', 'cat_flag_m365', 'cat_flag_google_workspace', 'cat_flag_mimecast', 'cat_flag_cloudflare', 'cat_flag_aws', 'cat_flag_gcp', 'cat_flag_wp_engine', 'cat_flag_wordpress', 'cat_flag_nginx', 'cat_flag_apache', 'cat_flag_litespeed', 'cat_flag_windows_iis', 'cat_flag_godaddy', 'cat_flag_network_solutions']
NUMERIC_COLUMNS = ['list_employee_count', 'list_annual_revenue_usd', 'business_maturity_score', 'digital_presence_score', 'enrichment_completeness', 'dq_percent', 'pages_crawled', 'pages_discovered', 'social_profile_count', 'loss_claim_count_5yr', 'loss_total_incurred_3yr', 'website_technology_count', 'ssl_certificate_count', 'domain_age_days', 'url_discovery_confidence', 'digital_risk_score', 'cyber_subscore', 'digital_asset_subscore', 'total_endpoints_scanned', 'endpoint_count', 'endpoints_with_cves', 'distinct_cve_count', 'internetdb_cve_count', 'high_epss_cve_count', 'cisa_kev_count', 'ransomware_associated_cve_count', 'critical_vulnerability_count', 'high_vulnerability_count', 'medium_vulnerability_count', 'low_vulnerability_count', 'misconfiguration_critical', 'misconfiguration_high', 'misconfiguration_medium', 'vulnerable_software_critical', 'vulnerable_software_high', 'exposed_systems_critical', 'exposed_systems_high', 'exposed_systems_info', 'encryption_weakness_high', 'information_leakage_high', 'total_dangerous_ports', 'rdp_exposed_count', 'smb_exposed_count', 'unprotected_web_endpoint_count', 'shadow_it_endpoint_count', 'spamhaus_listed_count', 'greynoise_malicious_count', 'breach_count', 'credential_exposure_count', 'median_days_unpatched', 'risk_flags_count', 'privacy_subscore', 'privacy_pages_scanned', 'third_party_trackers', 'cookies', 'canvas_fingerprinters', 'session_recorders', 'key_logging', 'fb_pixel_events', 'practice_area_count', 'lens_cve', 'lens_severity', 'lens_cat', 'cve_composite', 'severity_composite', 'cat_composite', 'cat_shared_flag_count', 'cat_shared_prevalence_sum', 'cat_hq_state_share', 'cat_naics_sector_share']
PLACEHOLDER_CANDIDATES = ['enrichment_completeness', 'pages_crawled', 'pages_discovered', 'social_profile_count', 'logo_found', 'has_prior_claims', 'loss_claim_count_5yr', 'loss_total_incurred_3yr', 'ssl_certificate_count', 'cisa_kev_count', 'ransomware_associated_cve_count', 'has_weaponized_exploits', 'critical_vulnerability_count', 'misconfiguration_critical', 'misconfiguration_high', 'vulnerable_software_critical', 'vulnerable_software_high', 'exposed_systems_critical', 'exposed_systems_high', 'encryption_weakness_high', 'shadow_it_endpoint_count', 'spamhaus_listed_count', 'greynoise_malicious_count', 'breach_count', 'credential_exposure_count', 'sanctions_checked']
DATE_FORMATS = {"domain_registered": "%Y-%m-%d", "domain_expires": "%Y-%m-%d", "threat_scanned_at": "ISO8601"}
required = {"organization_id", "domain"}
assert required <= set(raw.columns), f"Missing required identifiers: {required-set(raw.columns)}"
extra_columns = sorted(set(raw.columns)-set(EXPECTED_COLUMNS))
missing_columns = sorted(set(EXPECTED_COLUMNS)-set(raw.columns))
print("New columns retained as text:", extra_columns)
print("Expected columns missing:", missing_columns)

clean = raw.copy()
changes = []
issues = []

def flag(mask, column, reason):
    for i in clean.index[mask.fillna(False)]:
        issues.append({"source_row": int(i)+2,
                       "organization_id": str(raw.at[i, "organization_id"]),
                       "column": column, "issue": reason,
                       "original_value": str(raw.at[i, column])})

for col in clean.columns:
    stripped = raw[col].str.strip()
    trimmed = int((stripped != raw[col]).sum())
    blanks = int(stripped.eq("").sum())
    clean[col] = stripped.mask(stripped.eq(""), pd.NA)
    changes.append({"column": col, "outer_whitespace_trimmed": trimmed,
                    "blank_cells": blanks})
normalized = clean.copy()

for col in BOOLEAN_COLUMNS:
    if col not in clean: continue
    values = clean[col].str.lower()
    mapping = {"t": True, "f": False, "true": True, "false": False, "1": True, "0": False}
    flag(values.notna() & ~values.isin(mapping), col, "invalid_boolean")
    clean[col] = values.map(mapping).astype("boolean")

for col in NUMERIC_COLUMNS:
    if col not in clean: continue
    parsed = pd.to_numeric(clean[col], errors="coerce")
    invalid = clean[col].notna() & (parsed.isna() | parsed.isin([float("inf"), -float("inf")]))
    flag(invalid, col, "invalid_or_nonfinite_number")
    clean[col] = parsed.mask(invalid).astype("Float64")
    flag(clean[col] < 0, col, "negative_value_review")
    if col.endswith("_count") or col in {"list_employee_count", "endpoint_count", "total_endpoints_scanned"}:
        flag(clean[col].notna() & (clean[col] % 1 != 0), col, "fractional_count_review")

for col, fmt in DATE_FORMATS.items():
    if col not in clean: continue
    parsed = pd.to_datetime(clean[col], format=fmt, errors="coerce", utc=True)
    flag(clean[col].notna() & parsed.isna(), col, "invalid_date")
    clean[col] = parsed

for col in ["digital_risk_score", "cyber_subscore", "privacy_subscore", "digital_asset_subscore",
            "business_maturity_score", "digital_presence_score", "dq_percent",
            "lens_cve", "lens_severity", "lens_cat"]:
    if col in clean:
        flag((clean[col] < 0) | (clean[col] > 100), col, "outside_expected_0_to_100_review")
if "url_discovery_confidence" in clean:
    flag((clean.url_discovery_confidence < 0) | (clean.url_discovery_confidence > 1),
         "url_discovery_confidence", "outside_expected_0_to_1_review")

for col in ["organization_id", "domain"]:
    flag(clean[col].isna(), col, "missing_identifier")
    flag(clean[col].notna() & clean[col].duplicated(keep=False), col, "duplicate_identifier")
clean["dq_duplicate_record"] = normalized.duplicated(keep=False)
if "threat_scanned_at" in clean:
    clean["dq_missing_scan_timestamp"] = clean.threat_scanned_at.isna()
    flag(clean.threat_scanned_at.isna(), "threat_scanned_at", "missing_timestamp_scan_status_unknown")
if "privacy_status" in clean:
    clean["dq_privacy_not_complete"] = clean.privacy_status.fillna("").ne("complete")
    flag(clean.dq_privacy_not_complete, "privacy_status", "privacy_scan_not_complete_or_unknown")
if {"endpoint_count", "total_endpoints_scanned"} <= set(clean):
    flag(clean.endpoint_count.ne(clean.total_endpoints_scanned), "endpoint_count", "endpoint_counts_disagree")
if {"domain_registered", "domain_expires"} <= set(clean):
    flag(clean.domain_expires < clean.domain_registered, "domain_expires", "expiry_before_registration")
if "has_practice_data" in clean:
    practice_cols = [c for c in raw if c.startswith("pa_") or c in ["practice_area_count", "full_service"]]
    if practice_cols:
        flag(clean.has_practice_data.eq(False) & clean[practice_cols].notna().any(axis=1),
             "has_practice_data", "practice_values_present_despite_false_flag")
# Record statistical extremes for review; they are not necessarily errors.
for col in ["list_employee_count", "list_annual_revenue_usd"]:
    if col not in clean: continue
    values = clean[col].dropna()
    if len(values) >= 4:
        q1, q3 = values.quantile([.25,.75]); iqr = q3-q1
        if iqr > 0:
            flag((clean[col] < q1-3*iqr) | (clean[col] > q3+3*iqr), col,
                 "extreme_value_3IQR_review_only")
issue_df = pd.DataFrame(issues, columns=["source_row", "organization_id", "column", "issue", "original_value"])
counts = issue_df.groupby("source_row").size() if len(issue_df) else pd.Series(dtype="int64")
clean["dq_issue_count"] = [int(counts.get(int(i)+2, 0)) for i in clean.index]
display(issue_df.groupby("issue").size().rename("flag_count").to_frame())

profile_rows = []
for col in raw.columns:
    distinct = int(clean[col].nunique(dropna=True))
    placeholder = col in PLACEHOLDER_CANDIDATES
    profile_rows.append({"column": col, "dtype": str(clean[col].dtype),
        "missing_before": int(normalized[col].isna().sum()),
        "missing_after": int(clean[col].isna().sum()),
        "missing_pct_after": round(100*clean[col].isna().mean(),2),
        "distinct_nonmissing": distinct,
        "constant_among_nonmissing": distinct == 1,
        "dictionary_placeholder_candidate": placeholder,
        "recommended_review": ("Confirm collection status with D2; do not interpret zero as safety" if placeholder
            else "No observed variation; retain as metadata/review missingness" if distinct <= 1
            else "Review suitability for selected business question")})
profile = pd.DataFrame(profile_rows)
display(profile.sort_values("missing_pct_after", ascending=False).head(20))
print("Constant among nonmissing:", int(profile.constant_among_nonmissing.sum()))
print("All missing:", int(profile.distinct_nonmissing.eq(0).sum()))

assert len(clean) == len(raw)
assert list(clean.columns[:len(raw.columns)]) == list(raw.columns)
assert clean.organization_id.equals(normalized.organization_id)
converted = set(BOOLEAN_COLUMNS + NUMERIC_COLUMNS + list(DATE_FORMATS))
for col in raw:
    if col not in converted:
        assert clean[col].equals(normalized[col]), f"Unexpected text change: {col}"
for col in set(NUMERIC_COLUMNS) & set(raw.columns):
    expected = pd.to_numeric(normalized[col], errors="coerce").astype("Float64")
    expected = expected.mask(expected.isin([float("inf"), -float("inf")]))
    pd.testing.assert_series_equal(clean[col], expected, check_names=False)
assert hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest() == source_hash

run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = OUTPUT_ROOT / (INPUT_PATH.stem + "_" + run_stamp)
out.mkdir(parents=True, exist_ok=False)
clean.to_csv(out / "full_cleaned.csv", index=False, na_rep="")
issue_df.to_csv(out / "quality_issues.csv", index=False)
profile.to_csv(out / "column_quality_report.csv", index=False)
pd.DataFrame(changes).to_csv(out / "formatting_changes.csv", index=False)
schema = {c: str(clean[c].dtype) for c in clean.columns}
(out / "cleaned_schema.json").write_text(json.dumps(schema, indent=2))
roundtrip = pd.read_csv(out / "full_cleaned.csv", dtype="string", keep_default_na=False)
assert len(roundtrip) == len(raw) and list(roundtrip) == list(clean)
assert roundtrip.organization_id.tolist() == clean.organization_id.fillna("").tolist()
summary = {
    "source_file": str(INPUT_PATH.resolve()), "source_sha256": source_hash,
    "run_utc": run_stamp, "python_version": platform.python_version(), "pandas_version": pd.__version__,
    "input_rows": len(raw), "input_columns": len(raw.columns),
    "output_rows": len(clean), "output_columns": len(clean.columns),
    "added_columns": list(clean.columns[len(raw.columns):]),
    "missing_expected_columns": missing_columns, "new_source_columns": extra_columns,
    "issue_count": len(issue_df), "firms_with_flags": int(clean.dq_issue_count.gt(0).sum()),
    "constant_columns": int(profile.constant_among_nonmissing.sum()),
    "rows_dropped": 0, "columns_dropped": 0, "missing_values_imputed": 0,
    "notes": ["Placeholder fields preserved; collection status needs D2 confirmation.",
              "CVE fields are inferred observations, not confirmed compromise.",
              "Scan timestamp missing does not prove no scan occurred.",
              "Statistical extremes are review flags, not corrected errors.",
              "No risk scores, model encoding, scaling or TDA performed."]}
(out / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
for filename in ("full_cleaned.csv", "cleaned_schema.json"):
    shutil.copyfile(out / filename, base / filename)
print("Saved audit snapshot to:", out.resolve())
print("Stage 2 inputs updated in:", base)
