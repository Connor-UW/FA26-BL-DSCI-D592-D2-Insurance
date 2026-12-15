# Integrated D2 workspace — Stage 4

For the combined project, run `scripts/4_D2_Portfolio_Analysis.ipynb` from the project root or `scripts/`. The input is `cleanup_outputs/full_prepared_reduced.csv`; the output is `outputs/portfolio_research/`. Install dependencies from the project root with `python -m pip install -r scripts/requirements.txt`. From this portfolio folder, run the bundled tests with `python -m pytest -q`. The original standalone instructions and original-input findings are retained below for reference.

# D2 Portfolio Intelligence

## About the project

The idea behind this project was to build on the data and risk lenses already provided by D2.ai. I wanted to see if there were patterns that might not be obvious when looking at each law firm individually, particularly when it comes to shared technology and economic exposure across the portfolio.

The goal is not to replace Mosaic or create another clustering tool. Instead, this pipeline provides additional information that underwriters and portfolio managers could use when reviewing firms and understanding how their risks may be connected.

The original dataset (`full.csv`) contains 507 law firms and 154 variables, including firm size, cybersecurity findings, technology information, and three existing risk lenses: CVE, Severity, and CAT (accumulation risk).

## What the pipeline does

| Python file | What it does |
| --- | --- |
| `src/data.py` | Checks missing values, constant columns and data quality, then prepares the variables for analysis. Missing measurements are not automatically treated as zero risk. |
| `src/anomaly.py` | Uses IQR, MAD, Isolation Forest and Local Outlier Factor to identify firms that look unusual compared with the rest of the portfolio. |
| `src/risk.py` | Compares the three risk lenses and examines which firms share technologies and how those exposures overlap. |
| `src/econometrics.py` | Uses logistic, Poisson and Negative Binomial regression to explore relationships between firm characteristics and observed security indicators. |
| `src/explainability.py` | Removes variables individually and in groups to see how the anomaly scores and review flags change. |
| `src/economic_concentration.py` | Compares technology exposure by number of firms, estimated employees and estimated revenue. It also checks whether the results depend heavily on the largest exposed firm. |
| `src/feature_selection.py` | Identifies potentially useful new variables while checking for missing data and overlap with existing risk lenses. |

All these scripts are connected through `run_pipeline.py`, so there is no need to run them separately. The original dataset is not modified.

## How to run it

The pipeline was tested using Python 3.13.5. Open a terminal inside the `d2_portfolio_pipeline` folder and place an authorized copy of `full.csv` inside a folder named `data`.

Create and activate a virtual environment, then install the required libraries (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `python -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same installation command.

Check that everything works:

```bash
python -m pytest -q
```

Run the complete pipeline on macOS/Linux:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_pipeline.py --input data/full.csv --output outputs
```

On Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"`, then run `python run_pipeline.py --input data/full.csv --output outputs`.

Once it finishes, open `outputs/research_report.html` in any web browser. On a Mac, you can also use:

```bash
open outputs/research_report.html
```

The settings in `config.json` can be adjusted without changing the Python scripts. The same dataset, settings and software environment should reproduce the results. Small numerical differences may occur across different computers.

## Understanding the results

The pipeline produces 50 additional variables and shortlists nine fields (four analytical candidates and five context fields). It also generates 20 summary tables.

| Output (inside `outputs/`) | What to look for |
| --- | --- |
| `research_report.html` | Start here for the overall results and findings. |
| `private/enriched_features.csv` | All 50 additional variables for the 507 firms. |
| `private/selected_features.csv` | A smaller set of nine fields to consider for Mosaic. |
| `private/anomaly_explanations.csv` | Information about what makes the flagged firms unusual. |
| `aggregate/economic_concentration.csv` | Technology exposure weighted by firm size. |
| `aggregate/scenario_results.csv` | Exposure to individual technologies and combinations of technologies, without counting the same firm twice. |
| `aggregate/econometric_results.csv` | Regression results and confidence intervals. |
| `aggregate/group_ablation.csv` | How the anomaly model changes when groups of variables are removed. |
| `aggregate/anomaly_robustness.csv` | How stable the anomaly results are under different settings and samples. |
| `aggregate/feature_selection.csv` | Why variables were selected or left out. |
| `run_manifest.json` | Dataset and output fingerprints, model settings and software versions for checking reproducibility. |

The two feature files can be joined to the original data using `organization_id`. They do not replace the existing risk lenses.

## Some interesting findings

One of the most interesting results was that a technology does not have to be widely used to represent a large share of the portfolio's estimated workforce. For example, Mimecast was detected in only 4.34% of the firms, but those firms represented 18.01% of estimated employees. This difference remained substantial even after removing the largest exposed firm.

The regression analysis also found that larger firms were less likely to have an absent DMARC record, an email security control. This is a statistical association, not evidence that firm size causes better security.

The anomaly model flagged 50 out of 497 eligible firms for further review. The ablation study showed that removing digital surface size (the number of scanned endpoints) changed the results more than removing any other tested group. The Jaccard similarity fell to 0.418. In simple terms, the original and reduced models selected quite different groups of firms. This suggests that unusual infrastructure size plays an important role in the model. The ablation uses a common LOF neighborhood of 62 rather than the original 20 to handle duplicate feature combinations. That change is evaluated separately in the results.

These numbers describe the supplied dataset, not confirmed cyber incidents or future losses.

## Limitations and future work

This is exploratory research based on one snapshot of 507 matched firms from an original list of 700. Employee counts and revenue are estimates, CVEs are inferred, and detecting a technology does not necessarily mean a firm depends on it operationally. An anomaly is not automatically a high-risk firm, and the review threshold does not measure the true prevalence of risk.

A future team could compare the shortlisted features with the actual Mosaic input schema, evaluate them using expert-reviewed cases or historical claims, and test the models on other portfolios or multiple scans over time. Loss simulation and insurance pricing would require additional data on policies, incidents and actual losses.

For now, this pipeline is intended as a reproducible starting point for further research and a way to complement the existing D2.ai workflow. Integration with Mosaic and predictive usefulness have not yet been validated.

The original data and firm-level results are confidential. Keep them local unless D2.ai explicitly approves sharing them, including in a private repository. Aggregate results also require sponsor approval.
