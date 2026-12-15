D2 CORE FILES FOR TEAM REVIEW

All seven workflow files are included, along with the revised report.

For the initial sponsor test, use full_prepared.csv and preparation_notes.json. Read D2_Full_Dataset_Preparation_Report.docx for the explanation.

To reproduce both stages:
1. Run D2_Data_Cleaning.ipynb on full.csv to produce full_cleaned.csv and cleaned_schema.json.
2. Run D2_Full_Preparation.ipynb on those two outputs to produce full_prepared.csv and preparation_notes.json.
Update local input and output paths before running on another machine.

No dataset values were modified for packaging. The newly uploaded preparation notebook is included unchanged; it was not executed during packaging. The report documents the current domain-age scaling limitation.
Optional cleaning audit CSVs and older baseline notebooks are omitted.
