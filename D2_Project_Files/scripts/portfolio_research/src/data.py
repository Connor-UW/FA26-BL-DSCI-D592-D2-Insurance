import re
from pathlib import Path
import numpy as np
import pandas as pd

ID = "organization_id"
LENSES = ["lens_cve", "lens_severity", "lens_cat"]
SCAN_COUNTS = ["rdp_exposed_count", "smb_exposed_count", "unprotected_web_endpoint_count", "misconfiguration_medium", "low_vulnerability_count", "endpoints_with_cves"]
PRIVACY_COUNTS = ["third_party_trackers", "cookies", "canvas_fingerprinters", "session_recorders", "key_logging", "fb_pixel_events"]
DIRECT = ["log_endpoints", "unprotected_rate", "log_medium_findings", "log_low_findings", "rdp_detected", "smb_detected"]
CONTINUOUS = DIRECT[:4]


def load_data(path):
    df = pd.read_csv(path, low_memory=False)
    required = {ID, *LENSES, *SCAN_COUNTS, *PRIVACY_COUNTS, "threat_scanned_at", "endpoint_count", "total_endpoints_scanned", "privacy_status", "privacy_pages_scanned", "has_practice_data", "list_employee_count", "list_annual_revenue_usd", "domain_age_days", "digital_presence_score", "waf_detected", "internetdb_cve_count", "high_epss_cve_count", "dmarc_policy", "domain_risk_flags", "mx_provider"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError("Missing or duplicate organization_id")
    flags = sorted(c for c in df if c.startswith("cat_flag_"))
    if not flags:
        raise ValueError("Missing CAT flags")
    for c in flags + ["waf_detected", "has_practice_data"]:
        vals = set(df[c].dropna().astype(str).str.lower())
        if not vals <= {"t", "f", "true", "false", "1", "0"}:
            raise ValueError(f"Invalid boolean values in {c}: {vals}")
    return df.sort_values(ID).set_index(ID)


def boolean(s):
    return s.astype("string").str.lower().map({"t": 1, "f": 0, "true": 1, "false": 0, "1": 1, "0": 0}).astype(float)


def numeric(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def nonnegative(s):
    x = numeric(s)
    return x.where(x >= 0)


def measurement_masks(d):
    n = nonnegative(d.total_endpoints_scanned)
    e = nonnegative(d.endpoint_count)
    ts = pd.to_datetime(d.threat_scanned_at, errors="coerce", utc=True)
    scan = ts.notna() & n.gt(0) & e.eq(n)
    privacy = d.privacy_status.eq("complete") & nonnegative(d.privacy_pages_scanned).gt(0)
    return scan, privacy


def valid_endpoint_count(d, c, scan):
    x = nonnegative(d[c])
    n = nonnegative(d.total_endpoints_scanned)
    return x.where(scan & x.le(n) & x.mod(1).eq(0))


def audit(d):
    scan, privacy = measurement_masks(d)
    n = nonnegative(d.total_endpoints_scanned)
    raw = pd.DataFrame({"column": d.columns, "dtype": d.dtypes.astype(str).values, "nonmissing": d.notna().sum().values, "missing": d.isna().sum().values, "distinct_nonmissing": d.nunique().values})
    raw["missing_pct"] = 100 * raw.missing / len(d)
    raw["constant_or_empty"] = raw.distinct_nonmissing.le(1)
    raw = raw.sort_values(["missing_pct", "column"], ascending=[False, True])
    m = pd.DataFrame(index=d.index)
    m["scan_eligible"] = scan.astype(int)
    m["privacy_complete"] = privacy.astype(int)
    m["practice_available"] = boolean(d.has_practice_data)
    m["scan_values_without_timestamp"] = (d.threat_scanned_at.isna() & n.notna()).astype(int)
    m["lens_cve_without_eligible_scan"] = (d.lens_cve.notna() & ~scan).astype(int)
    for c in ["rdp_exposed_count", "smb_exposed_count", "unprotected_web_endpoint_count", "endpoints_with_cves"]:
        m[f"invalid_{c}"] = (numeric(d[c]).notna() & ((numeric(d[c]) < 0) | (numeric(d[c]) > n) | numeric(d[c]).mod(1).ne(0))).astype(int)
    groups = {"firmographics": ["list_employee_count", "list_annual_revenue_usd", "domain_age_days", "digital_presence_score"], "scan": SCAN_COUNTS, "privacy": PRIVACY_COUNTS, "lenses": LENSES, "technology_flags": sorted(c for c in d if c.startswith("cat_flag_"))}
    for name, cols in groups.items():
        observed = d[cols].notna()
        if name == "scan":
            observed = observed & np.broadcast_to(scan.to_numpy()[:, None], observed.shape)
            for c in set(cols) & {"rdp_exposed_count", "smb_exposed_count", "unprotected_web_endpoint_count", "endpoints_with_cves"}:
                observed[c] = valid_endpoint_count(d, c, scan).notna()
        if name == "privacy":
            observed = observed & np.broadcast_to(privacy.to_numpy()[:, None], observed.shape)
        m[f"{name}_coverage"] = observed.mean(axis=1)
    cols = [c for c in m if c.endswith("_coverage")]
    coverage = m[cols].agg(["mean", "min", "median", "max"]).T.reset_index(names="measurement_group")
    pattern = m[["scan_eligible", "privacy_complete", "practice_available"]].value_counts(dropna=False).rename("firms").reset_index()
    return raw, m, coverage, pattern


def engineer(d):
    scan, privacy = measurement_masks(d)
    n = nonnegative(d.total_endpoints_scanned).where(scan)
    f = pd.DataFrame(index=d.index)
    f["log_endpoints"] = np.log1p(n)
    f["unprotected_rate"] = valid_endpoint_count(d, "unprotected_web_endpoint_count", scan) / n
    f["log_medium_findings"] = np.log1p(nonnegative(d.misconfiguration_medium).where(scan))
    f["log_low_findings"] = np.log1p(nonnegative(d.low_vulnerability_count).where(scan))
    for key in ["rdp", "smb"]:
        count = valid_endpoint_count(d, f"{key}_exposed_count", scan)
        f[f"{key}_detected"] = count.gt(0).where(count.notna()).astype(float)
    f["inferred_cve_endpoint_rate"] = valid_endpoint_count(d, "endpoints_with_cves", scan) / n
    f["log_inferred_cves"] = np.log1p(nonnegative(d.internetdb_cve_count).where(scan))
    f["log_estimated_revenue"] = np.log1p(nonnegative(d.list_annual_revenue_usd))
    f["log_estimated_employees"] = np.log1p(nonnegative(d.list_employee_count))
    f["log_domain_age"] = np.log1p(nonnegative(d.domain_age_days))
    f["digital_presence"] = numeric(d.digital_presence_score)
    f["privacy_trackers_per_page"] = nonnegative(d.third_party_trackers).where(privacy) / nonnegative(d.privacy_pages_scanned).where(privacy)
    f["waf_not_detected"] = 1 - boolean(d.waf_detected)
    no_dmarc = d.domain_risk_flags.astype("string").str.split(";").apply(lambda v: isinstance(v, list) and "no_dmarc" in [s.strip() for s in v])
    record = d.dmarc_policy.astype("string").str.extract(r"(?i)(?:^|;)\s*p\s*=\s*(none|quarantine|reject)(?:\s*;|\s*$)", expand=False).notna()
    f["dmarc_absent_flag"] = pd.Series(np.nan, index=d.index)
    f.loc[no_dmarc & ~record, "dmarc_absent_flag"] = 1
    f.loc[record & ~no_dmarc, "dmarc_absent_flag"] = 0
    return f
