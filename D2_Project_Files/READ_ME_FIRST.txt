# D2 CORE FILES

This workspace contains the data cleaning, preparation, reduction, and portfolio intelligence workflows for the original D2 dataset of 507 law firms.

## Running the Workflow

1. **`D2_Data_Cleaning.ipynb`** — Processes `full.csv` to produce `full_cleaned.csv` and `cleaned_schema.json`. Standardizes data types and identifies data quality issues.

2. **`D2_Full_Preparation.ipynb`** — Uses the cleaned dataset and schema to produce `full_prepared.csv` and `preparation_notes.json`. Performs feature engineering, categorical encoding, and numerical scaling.

3. **`D2_Data_Reduction.ipynb`** — Uses `full_prepared.csv` to remove constant columns, identify potentially unpopulated columns, detect duplicate rows, and categorize missingness. Results are saved in `cleanup_outputs/`.

4. **`D2_Portfolio_Analysis.ipynb`** — Uses `full_prepared.csv` to execute the portfolio intelligence pipeline located in `scripts/portfolio_research/`. Performs anomaly detection, risk analysis, econometric modeling, economic concentration analysis, and feature selection. Results are saved in `outputs/portfolio_research/`.

## Dataset Progression

| Dataset | Rows | Columns |
|---|---:|---:|
| `full.csv` | 507 | 154 |
| `full_cleaned.csv` | 507 | 158 |
| `full_prepared.csv` | 507 | 197 |
| `full_prepared_reduced.csv` | 507 | 186 |

## Setup

Install the required Python libraries in your virtual environment:

```powershell
python -m pip install pandas ipykernel
python -m pip install -r scripts/portfolio_research/requirements.txt
```

Update local input and output paths before running on another machine. The portfolio intelligence modules are connected through `run_pipeline.py` and do not need to be executed individually.

If the intermediate datasets are already available, the preceding notebooks do not need to be rerun.

## Supporting Documentation

- `D2_Full_Dataset_Preparation_Report.docx` — Data cleaning and preparation methodology, including the domain-age scaling limitation.
- `scripts/portfolio_research/README.md` — Portfolio intelligence methodology, execution instructions, findings, and limitations.
- `outputs/portfolio_research/research_report.html` — Portfolio analysis results after execution.

## Notes

No firm records are removed, no missing values are imputed, and the original dataset remains unchanged. Potentially unpopulated columns are identified but retained.

The portfolio intelligence pipeline currently uses the unreduced prepared dataset. Overlapping preprocessing operations and compatibility with the reduced dataset require further validation.

The portfolio analysis is exploratory and is intended to complement Mosaic rather than replace it. Integration with Mosaic and predictive usefulness have not yet been validated.

The original datasets, firm-level results, and aggregate results require sponsor approval before distribution.