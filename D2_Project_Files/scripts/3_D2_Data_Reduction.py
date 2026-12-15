# If pandas is missing, run the following line in your terminal:
# python -m pip install pandas
from pathlib import Path
import hashlib
import pandas as pd

# Adjust these paths if your files are in a different folder.
base = Path(__file__).resolve().parent.parent
INPUT_FILE = (base / "full_prepared.csv").resolve()
directory = (base / "cleanup_outputs").resolve()
OUTPUT_FILE = directory / "full_prepared_reduced.csv"
CONSTANT_FILE = directory / "constant_columns.csv"
POTENTIALLY_EMPTY_FILE = directory / "potentially_empty_columns.csv"
DUPLICATE_FILE = directory / "duplicate_rows.csv"
MISSING_FILE = directory / "missingness.csv"

# Preserve the prepared CSV's field values and identifiers exactly as text.
# Only blank cells count as missing; literal NA/NULL text is preserved.
if INPUT_FILE in {OUTPUT_FILE, CONSTANT_FILE, POTENTIALLY_EMPTY_FILE, DUPLICATE_FILE, MISSING_FILE}:
    raise ValueError("Input must not be overwritten by any output file.")
if not INPUT_FILE.is_file():
    raise FileNotFoundError(f"Missing {INPUT_FILE}. Run Stage 2 first.")
input_hash = hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest()
df = pd.read_csv(INPUT_FILE, dtype="string", keep_default_na=False, na_values=[""])
if df.empty:
    raise ValueError("Input CSV contains no records.")
if "organization_id" not in df or df["organization_id"].isna().any() or not df["organization_id"].is_unique:
    raise ValueError("Input must contain unique nonmissing organization IDs.")
directory.mkdir(parents=True, exist_ok=True)

# Define unpopulated values
unpopulated_values = {"0", "0.0", "f", "false", ""}

# Find constant columns
constant_columns = [c for c in df.columns[df.nunique(dropna=False) == 1] if c != "organization_id"]

# Remove constant columns
df_cleaned = df.drop(columns=constant_columns)

# Normalize remaining values once
df_normalized = df_cleaned.astype("string").apply(
    lambda column: column.str.strip().str.lower()
)

# Find potentially empty columns
potentially_empty_columns = df_normalized.columns[
    df_normalized.fillna("").isin(unpopulated_values).all()
].tolist()

# Print identified column counts
print("| # of constant columns identified:", len(constant_columns), " |")
print("| # of potentially empty columns identified:", len(potentially_empty_columns), " |")

# Store constant columns and values
df_constant = pd.DataFrame({
    "column_name": constant_columns,
    "constant_value": df[constant_columns].iloc[0].values
})

# Save constant columns
df_constant.to_csv(CONSTANT_FILE, index=False, mode="w")

# Extract potentially empty column types
unpopulated_types = {
    column: ", ".join(
        df_normalized[column].fillna("NaN")
        .replace({
            "0.0": "0",
            "false": "f",
            "": "Empty",
            "nan": "NaN"
        })
        .unique()
    )
    for column in potentially_empty_columns
}

# Store potentially empty columns and types
df_unpopulated = pd.DataFrame({
    "column_name": potentially_empty_columns,
    "unpopulated_type": list(unpopulated_types.values())
})

# Save potentially empty columns
df_unpopulated.to_csv(POTENTIALLY_EMPTY_FILE, index=False, mode="w")

# Find duplicate rows
df_duplicates = df_cleaned[
    df_cleaned.duplicated(keep=False)
].copy()

# Print duplicate row count
print("| # of duplicate rows identified:", df_cleaned.duplicated().sum(), " |")

# Save duplicate rows
df_duplicates.to_csv(DUPLICATE_FILE, index=False, mode="w")

# Calculate missingness percentages
missing_percentage = df_cleaned.isna().mean() * 100

# Define missingness categories (lower bound inclusive, upper exclusive)
missing_categories = {
    f"{start}-{start + 10}%": missing_percentage[
        (missing_percentage >= start) & (missing_percentage < start + 10)
    ].index.tolist()
    for start in range(10, 90, 10)
}

missing_categories["90-100%"] = missing_percentage[
    missing_percentage >= 90].index.tolist()

# Store columns by missingness category
df_missing = pd.DataFrame({
    category: pd.Series(columns)
    for category, columns in missing_categories.items()
})

# Print missingness counts
print("| # of columns with 10%+ missingness:", (missing_percentage >= 10).sum(), " |")

# Save missingness categories
df_missing.to_csv(MISSING_FILE, index=False, mode="w")

# Save reduced dataset; no records or nonconstant fields are modified.
assert len(df_cleaned) == len(df)
df_cleaned.to_csv(OUTPUT_FILE, index=False, mode="w")
saved = pd.read_csv(OUTPUT_FILE, dtype="string", keep_default_na=False, na_values=[""])
pd.testing.assert_frame_equal(saved, df.drop(columns=constant_columns))
assert saved["organization_id"].is_unique
assert all(df[c].nunique(dropna=False) == 1 for c in constant_columns)
assert set(potentially_empty_columns).issubset(saved.columns)
assert hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest() == input_hash
print("Output and input integrity checks passed.")
print(f"Input shape: {df.shape}; output shape: {df_cleaned.shape}")

# Confirm saved files in print statements
print(f"Created/overwritten: {OUTPUT_FILE.resolve()}")
print(f"Created/overwritten: {CONSTANT_FILE.resolve()}")
print(f"Created/overwritten: {POTENTIALLY_EMPTY_FILE.resolve()}")
print(f"Created/overwritten: {DUPLICATE_FILE.resolve()}")
print(f"Created/overwritten: {MISSING_FILE.resolve()}")
