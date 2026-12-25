# AI Resume Screening System

A Streamlit web app that ranks fictional or user-provided text resumes against a job description. It extends my [Future Interns ML Task 3 project](https://github.com/santanu737/FUTURE_ML_03) with an interactive web interface.

## Features

- Paste a job description and upload multiple `.txt` or text-based `.pdf` resumes.
- Rank candidates by final score and review skill match, TF-IDF similarity, experience score, and missing skills.
- Download the ranked results as a CSV file.
- Select **Try sample data** to use the fictional resumes in `data/resumes/` and the job description in `data/job_description.txt`.

The app extracts selectable text from PDFs; scanned/image-only PDFs and password-protected PDFs are not supported. It reuses the notebook's text cleaning, skill extraction, job-description parsing, and scoring formulas.

Experience is counted from explicit statements such as "2 years of experience." If no statement is found, the experience score uses 0 and the table shows "Not found."

> Screening aid only, not a hiring decision. Do not upload real people's resumes.

## Run locally

From the project folder, create and activate a virtual environment and install the requirements.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS or Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL after the app starts. The original notebook workflow is available in `resume_screening.ipynb`.
