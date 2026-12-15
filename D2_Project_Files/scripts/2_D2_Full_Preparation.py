from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import shutil

import numpy as np
import pandas as pd


# ============================================================
# 1. INPUT AND OUTPUT LOCATIONS
# ============================================================

base = Path(__file__).resolve().parent.parent
SOURCE_FOLDER = base
INPUT_PATH = SOURCE_FOLDER / "full_cleaned.csv"
SCHEMA_PATH = SOURCE_FOLDER / "cleaned_schema.json"
OUTPUT_ROOT = base / "preparation_outputs"

assert INPUT_PATH.is_file(), f"Missing file: {INPUT_PATH}"
assert SCHEMA_PATH.is_file(), f"Missing file: {SCHEMA_PATH}"

source_hash = hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()


# ============================================================
# 2. LOAD THE COMPLETE CLEANED DATASET
# ============================================================

# Read as text initially to preserve IDs and classification codes.
original = pd.read_csv(
    INPUT_PATH,
    dtype="string",
    keep_default_na=False,
)

with SCHEMA_PATH.open(encoding="utf-8") as file:
    schema = json.load(file)

if set(schema) != set(original.columns):
    raise ValueError("Cleaned CSV and schema columns do not match. Rerun Stage 1 together.")

prepared = original.copy()

for column in prepared.columns:
    values = prepared[column].str.strip()
    prepared[column] = values.mask(values.eq(""), pd.NA)

assert "organization_id" in prepared.columns
assert prepared["organization_id"].notna().all(), (
    "Missing organization IDs must be resolved first."
)
assert not prepared["organization_id"].duplicated().any(), (
    "Duplicate organization IDs must be resolved first."
)

original_columns = list(prepared.columns)
original_ids = prepared["organization_id"].copy()

added_definitions = {}
review_log = []
scaling_parameters = {}


def record_issues(mask, column, reason):
    """Keep the source value and record the issue separately."""
    for index in prepared.index[mask.fillna(False)]:
        review_log.append({
            "organization_id": prepared.at[index, "organization_id"],
            "column": column,
            "reason": reason,
            "source_value": original.at[index, column],
        })


def add_column(name, values, description):
    """Prevent accidental replacement of an existing column."""
    if name in prepared.columns:
        raise ValueError(f"Column already exists: {name}")

    prepared[name] = values
    added_definitions[name] = description


print(
    f"Loaded {len(prepared)} firms "
    f"and {len(original_columns)} existing columns."
)


# ============================================================
# 3. READ NUMERIC VALUES USING THE CLEANING SCHEMA
# ============================================================

# Original columns remain intact.
# Parsed numeric values are used only for derived features.
numeric = {}

numeric_type_names = {
    "float64", "float32",
    "int64", "int32",
    "uint64", "uint32",
}

for column in original_columns:
    dtype = str(schema.get(column, "")).lower()

    if dtype not in numeric_type_names:
        continue

    if column.startswith("dq_"):
        continue

    values = pd.to_numeric(
        prepared[column],
        errors="coerce",
    ).astype("Float64")

    invalid = (
        prepared[column].notna()
        & (
            values.isna()
            | values.isin([np.inf, -np.inf])
        )
    )

    record_issues(
        invalid,
        column,
        "Cannot use value as a finite number",
    )

    numeric[column] = values.mask(invalid)


# ============================================================
# 4. ADD DMARC POLICY AS A READABLE CATEGORY
# ============================================================

def parse_dmarc(value):
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()

    # Require a recognizable DMARC version tag.
    version_found = re.search(
        r"(?:^|;)\s*v\s*=\s*DMARC1\s*(?:;|$)",
        text,
        flags=re.IGNORECASE,
    )

    if not version_found:
        return pd.NA

    policies = re.findall(
        r"(?:^|;)\s*p\s*=\s*([^;\s]+)",
        text,
        flags=re.IGNORECASE,
    )

    if len(policies) != 1:
        return pd.NA

    policy = policies[0].lower()

    return (
        policy
        if policy in {"none", "quarantine", "reject"}
        else pd.NA
    )


if "dmarc_policy" in prepared.columns:
    policy = (
        prepared["dmarc_policy"]
        .apply(parse_dmarc)
        .astype("string")
    )

    add_column(
        "derived_dmarc_policy_type",
        policy,
        "Parsed DMARC p= policy. Blank means missing or unrecognized, "
        "not confirmed absence of DMARC.",
    )

    record_issues(
        prepared["dmarc_policy"].notna() & policy.isna(),
        "dmarc_policy",
        "DMARC record present but policy could not be parsed",
    )

    # Missing policy remains missing in all three indicators.
    for category in ["none", "quarantine", "reject"]:
        indicator = policy.eq(category).astype("Int64")

        add_column(
            f"derived_dmarc_{category}",
            indicator,
            f"1 when parsed policy is {category}, otherwise 0. "
            "Blank when policy is unknown.",
        )


# ============================================================
# 5. ADD SIMPLE EXPOSURE INDICATORS
# ============================================================

for column, output_name in [
    ("rdp_exposed_count", "derived_rdp_exposure_observed"),
    ("smb_exposed_count", "derived_smb_exposure_observed"),
]:
    if column not in numeric:
        continue

    values = numeric[column]

    valid = (
        values.notna()
        & values.ge(0)
        & values.mod(1).eq(0)
    ).fillna(False)

    indicator = pd.Series(
        pd.NA,
        index=prepared.index,
        dtype="Int64",
    )

    indicator.loc[valid] = (
        values.loc[valid].gt(0).astype("Int64")
    )

    add_column(
        output_name,
        indicator,
        f"1 when {column} is positive, 0 for an observed zero, "
        "blank for missing/invalid counts. "
        "Does not establish enterprise-wide security.",
    )


# ============================================================
# 6. ADD MEASUREMENT-AVAILABILITY FLAGS
# ============================================================

# A separate flag helps distinguish missing information from zero.
# Existing dq_ fields are retained, not used as risk features.

for column in [
    "threat_scanned_at",
    "dmarc_policy",
    "industry_description",
    "list_employee_count",
    "list_annual_revenue_usd",
]:
    if column not in prepared.columns:
        continue

    add_column(
        f"dq_missing_{column}",
        prepared[column].isna().astype("Int64"),
        f"1 when {column} is blank, otherwise 0. "
        "This checks availability, not correctness.",
    )


# ============================================================
# 7. DEFINE SOURCE FIELDS THAT SHOULD NOT BE SCALED
# ============================================================

# The original dictionary identified these as uncollected/default
# fields in the supplied snapshot.
# Preserve their values, but do not treat them as meaningful
# numeric measurements or generate scaled versions.
#
# If D2 provides corrected data, reconfirm this list.

PLACEHOLDER_CANDIDATES = {
    "enrichment_completeness",
    "pages_crawled",
    "pages_discovered",
    "social_profile_count",
    "loss_claim_count_5yr",
    "loss_total_incurred_3yr",
    "ssl_certificate_count",
    "cisa_kev_count",
    "ransomware_associated_cve_count",
    "critical_vulnerability_count",
    "misconfiguration_critical",
    "misconfiguration_high",
    "vulnerable_software_critical",
    "vulnerable_software_high",
    "exposed_systems_critical",
    "exposed_systems_high",
    "encryption_weakness_high",
    "shadow_it_endpoint_count",
    "spamhaus_listed_count",
    "greynoise_malicious_count",
    "breach_count",
    "credential_exposure_count",
}

# Selected nonnegative measurements for optional log scaling.
# Existing scores and composites remain unchanged.
SCALE_CANDIDATES = [
    "list_employee_count",
    "list_annual_revenue_usd",
    "website_technology_count",
    "domain_age_days",
    "total_endpoints_scanned",
    "endpoint_count",
    "endpoints_with_cves",
    "distinct_cve_count",
    "internetdb_cve_count",
    "high_epss_cve_count",
    "high_vulnerability_count",
    "medium_vulnerability_count",
    "low_vulnerability_count",
    "misconfiguration_medium",
    "exposed_systems_info",
    "information_leakage_high",
    "total_dangerous_ports",
    "rdp_exposed_count",
    "smb_exposed_count",
    "unprotected_web_endpoint_count",
    "median_days_unpatched",
    "risk_flags_count",
    "third_party_trackers",
    "cookies",
    "canvas_fingerprinters",
    "session_recorders",
    "key_logging",
    "fb_pixel_events",
    "practice_area_count",
]

PRIVACY_MEASUREMENTS = {
    "third_party_trackers",
    "cookies",
    "canvas_fingerprinters",
    "session_recorders",
    "key_logging",
    "fb_pixel_events",
}

integer_measurements = set(SCALE_CANDIDATES) - {
    "list_annual_revenue_usd",
    "median_days_unpatched",
}

column_decisions = []


# ============================================================
# 8. ADD OPTIONAL SCALED FEATURES WITHOUT DROPPING ROWS
# ============================================================

for column in SCALE_CANDIDATES:
    if column not in numeric:
        continue

    if column in PLACEHOLDER_CANDIDATES:
        continue

    values = numeric[column].copy()

    # Negative values are not valid for these measurements.
    negative = values.lt(0).fillna(False)

    record_issues(
        negative,
        column,
        "Negative measurement: omitted from derived scaling",
    )

    values = values.mask(negative)

    if column in integer_measurements:
        fractional = (
            values.notna() & values.mod(1).ne(0)
        ).fillna(False)

        record_issues(
            fractional,
            column,
            "Fractional count/day value: omitted from derived scaling",
        )

        values = values.mask(fractional)

    # Zero employees is uncertain, rather than a verified firm size.
    if column == "list_employee_count":
        zero = values.eq(0).fillna(False)

        record_issues(
            zero,
            column,
            "Zero employee estimate: omitted from derived scaling",
        )

        values = values.mask(zero)

    # Only completed privacy scans contribute to new scaled
    # privacy features. Original values remain in their columns.
    if column in PRIVACY_MEASUREMENTS:
        if "privacy_status" in prepared.columns:
            completed = (
                prepared["privacy_status"]
                .str.lower()
                .eq("complete")
                .fillna(False)
            )
        else:
            completed = pd.Series(
                False,
                index=prepared.index,
            )

        values = values.where(completed)

    # Practice measurements require an explicit availability flag.
    if column == "practice_area_count":
        if "has_practice_data" in prepared.columns:
            available = (
                prepared["has_practice_data"]
                .str.lower()
                .isin(["t", "true", "1"])
            )
        else:
            available = pd.Series(False, index=prepared.index)

        values = values.where(available)

    valid_count = int(values.notna().sum())
    distinct_count = int(values.nunique(dropna=True))

    if valid_count < 2 or distinct_count < 2:
        column_decisions.append({
            "column": column,
            "action": "No scaled column added",
            "reason": "Insufficient valid variation",
            "valid_count": valid_count,
        })
        continue

    # Log transformation reduces the influence of large counts.
    transformed = pd.Series(
        np.nan,
        index=prepared.index,
        dtype="float64",
    )

    valid = values.notna()

    transformed.loc[valid] = np.log1p(
        values.loc[valid].astype(float)
    )

    mean = float(transformed.mean())
    std = float(transformed.std(ddof=0))

    if not np.isfinite(std) or std <= 0:
        continue

    scaled = (transformed - mean) / std
    output_name = f"scaled_log1p_{column}"

    add_column(
        output_name,
        scaled,
        f"log(1 + {column}), then subtract its valid-value mean "
        "and divide by its population standard deviation. "
        "Missing/ineligible values remain blank. "
        "An optional similarity feature, not a risk score.",
    )

    scaling_parameters[output_name] = {
        "source_column": column,
        "valid_count": valid_count,
        "log_mean": mean,
        "log_population_std": std,
    }

    column_decisions.append({
        "column": column,
        "action": "Scaled column added",
        "reason": "Valid nonnegative measurements with variation",
        "valid_count": valid_count,
    })


# ============================================================
# 9. VERIFY THE COMPLETE DATASET
# ============================================================

assert len(prepared) == len(original), "Unexpected row removal."
assert prepared["organization_id"].equals(original_ids)
assert set(original_columns).issubset(prepared.columns)

# Verify that existing columns received only whitespace/blank cleanup.
for column in original_columns:
    expected = original[column].str.strip()
    expected = expected.mask(expected.eq(""), pd.NA)

    pd.testing.assert_series_equal(
        prepared[column],
        expected,
        check_names=False,
    )

# Optional scaled features may contain blanks, but not infinities.
for column in scaling_parameters:
    nonmissing = prepared[column].dropna().astype(float)
    assert np.isfinite(nonmissing).all(), column

assert (
    hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()
    == source_hash
), "The input file changed."


# ============================================================
# 10. EXPORT ONE COMPLETE CSV
# ============================================================

run_stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S_%fZ"
)

output_folder = OUTPUT_ROOT / run_stamp
output_folder.mkdir(parents=True, exist_ok=False)

final_path = output_folder / "full_prepared.csv"

prepared.to_csv(
    final_path,
    index=False,
    na_rep="",
)

# Supporting documentation is for your records.
# The main file to share is full_prepared.csv.
documentation = {
    "source_file": str(INPUT_PATH),
    "source_sha256": source_hash,
    "rows": len(prepared),
    "original_columns": len(original_columns),
    "final_columns": len(prepared.columns),
    "added_columns": added_definitions,
    "scaling_parameters": scaling_parameters,
    "column_decisions": column_decisions,
    "placeholder_candidates": sorted(PLACEHOLDER_CANDIDATES),
    "review_items": review_log,
    "notes": [
        "All source rows and columns retained.",
        "No missing values filled with averages or zeros.",
        "Existing scores and lenses not recalculated.",
        "Existing technology flags retained; no duplicate flags generated.",
        "Scaled columns are optional; do not automatically select both "
        "a source feature and its scaled version for similarity.",
        "Scaling parameters use available valid values separately "
        "for each feature, not one common complete-case population.",
        "Source uncertainties remain unresolved pending D2 clarification.",
    ],
}

with (output_folder / "preparation_notes.json").open("w", encoding="utf-8") as file:
    json.dump(documentation, file, indent=2)

# Check the saved CSV structure and ID ordering.
saved = pd.read_csv(
    final_path,
    dtype="string",
    keep_default_na=False,
)

assert len(saved) == len(prepared)
assert list(saved.columns) == list(prepared.columns)
assert saved["organization_id"].tolist() == original_ids.tolist()

for filename in ("full_prepared.csv", "preparation_notes.json"):
    shutil.copyfile(output_folder / filename, base / filename)

print("\nFINISHED")
print(f"Firms retained: {len(prepared)}")
print(f"Existing columns retained: {len(original_columns)}")
print(f"New columns added: {len(added_definitions)}")
print(f"Total columns: {len(prepared.columns)}")
print(f"Review items recorded: {len(review_log)}")
print("\nArchived snapshot:", output_folder)
print("Stage 3 input:", base / "full_prepared.csv")
print("Preparation notes:", base / "preparation_notes.json")
