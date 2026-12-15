D2 CORE FILES

Open the entire project folder in Visual Studio Code, not just scripts/. Use the Python and Jupyter extensions. The original portfolio pipeline was tested with Python 3.13.5; use Python 3.13 for the shared environment.

Windows PowerShell (from the project root):
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r scripts/requirements.txt

Select the .venv Python interpreter as the kernel in each notebook. Run All in the following order. Paths resolve automatically from the project root or scripts/; no manual copies are needed between stages.

1. scripts/1_D2_Data_Cleaning.ipynb: full.csv -> full_cleaned.csv and cleaned_schema.json. A timestamped audit snapshot is saved to cleaning_outputs/.
2. scripts/2_D2_Full_Preparation.ipynb: full_cleaned.csv + cleaned_schema.json -> full_prepared.csv and preparation_notes.json. A timestamped snapshot is saved to preparation_outputs/.
3. scripts/3_D2_Data_Reduction.ipynb: full_prepared.csv -> cleanup_outputs/full_prepared_reduced.csv and four profiling reports.
4. scripts/4_D2_Portfolio_Analysis.ipynb: cleanup_outputs/full_prepared_reduced.csv -> outputs/portfolio_research/. The notebook calls run_pipeline.py and its existing source modules. Open outputs/portfolio_research/research_report.html for the new results.

The original full.csv is never overwritten. Stages 1 and 2 replace their generated root CSV/JSON pairs after validation; Stages 3 and 4 replace their generated outputs. If matching intermediate files already exist, start at the next stage. To reproduce the entire workflow, start at Stage 1.

Dataset sizes (supplied snapshot): 507 x 154 original; 507 x 158 cleaned; 507 x 197 prepared; 507 x 186 reduced. Stage 4 produces 50 analytical features, nine shortlisted fields and 20 aggregate tables.

Optional unit tests (from the project root, after installing dependencies):
    Push-Location scripts/portfolio_research
    ..\..\.venv\Scripts\python.exe -m pytest -q
    Pop-Location

Supporting documentation:
- D2_Full_Pipeline_Report_Final.docx: methodology, results and limitations.
- scripts/portfolio_research/README.md: original portfolio methodology and standalone instructions, with integrated execution notes.
- Root research_report.html: historical report from the original standalone portfolio run. The integrated report is generated separately in outputs/portfolio_research/.
- individual_contribution/: original individual work retained for reference; not used by the integrated notebooks.

No firm records are removed, no missing values are imputed in the preparation stages, and existing D2 risk lenses are retained. Potentially unpopulated columns are identified but retained. The domain-age scaling restriction remains documented. The portfolio analysis is exploratory; Mosaic integration and predictive usefulness are not validated. Small numerical differences may occur across environments.

The datasets, firm-level outputs, and aggregate results require sponsor approval before distribution, including to private repositories. Do not upload .venv or cache folders.
