import glob
import io
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SKILLS_DB = [
    "python", "java", "c++", "sql", "excel", "git", "linux", "docker", "kubernetes", "aws", "terraform", "ci/cd",
    "machine learning", "deep learning", "nlp", "statistics", "data visualization", "scikit-learn", "pandas", "numpy",
    "matplotlib", "tensorflow", "pytorch", "power bi", "tableau",
    "html", "css", "javascript", "react", "node.js", "mongodb", "rest api",
]


def clean_text(t):
    t = t.lower()
    t = re.sub(r"[^a-z0-9+#./\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_skills(text):
    text = clean_text(text)
    found = set()
    for s in SKILLS_DB:
        if re.search(r"(?<![\w+#])" + re.escape(s) + r"(?![\w+#])", text):
            found.add(s)
    return found


def parse_jd(text):
    low = text.lower()
    req_part = low.split("required skills")[1].split("nice to have")[0] if "required skills" in low else low
    nice_part = low.split("nice to have")[1] if "nice to have" in low else ""
    m = re.search(r"(\d+)\+?\s*years", nice_part.split("experience")[-1] if "experience" in nice_part else low)
    years = int(m.group(1)) if m else 0
    return extract_skills(req_part), extract_skills(nice_part.split("experience")[0]), years


def get_years(text):
    experience_pattern = (
        r"(?<!\d)(\d+)\+?\s+years?\s+"
        r"(?:(?:of|combined|project|and|professional|practical|industry|work|relevant|total|hands-on)\s+)"
        r"{0,6}experience\b"
    )
    m = re.search(
        experience_pattern,
        text,
        re.IGNORECASE,
    )
    return int(m.group(1)) if m else None


def get_candidate_name(text):
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        name_match = re.match(
            r"^(?:(?:candidate|applicant)\s+)?name\s*[:\-]\s*(.*)$",
            line,
            re.IGNORECASE,
        )
        if name_match:
            line = name_match.group(1)
        elif re.match(
            r"^(?:e-?mail|phone|mobile|location|address|contact|linkedin|website)\b",
            line,
            re.IGNORECASE,
        ):
            continue

        line = re.split(r"\s*(?:\||•|·)\s*|\s+[–—-]\s+|\s{2,}", line, maxsplit=1)[0]
        contact = re.search(
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\w)\+?\d[\d().\s-]{6,}\d(?!\w)",
            line,
        )
        if contact:
            line = line[:contact.start()]

        name = line.strip(" ,;:-|")
        if name and not re.search(r"[\d@]", name):
            return name
    return "Not found"


def rank_candidates(df, jd_text):
    required, preferred, min_years = parse_jd(jd_text)
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(list(df["clean"]) + [clean_text(jd_text)])
    sim = cosine_similarity(mat[:-1], mat[-1]).ravel()

    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        req_hit = r["skills"] & required
        pref_hit = r["skills"] & preferred
        req_score = len(req_hit) / len(required) if required else 0
        pref_score = len(pref_hit) / len(preferred) if preferred else 0
        skill_score = 0.75 * req_score + 0.25 * pref_score
        exp_score = min(r["years"] / min_years, 1.0) if min_years else 1.0
        final = 0.60 * skill_score + 0.25 * sim[i] + 0.15 * exp_score
        rows.append({
            "name": r["name"], "file": r["file"], "years": r["years"],
            "experience_found": r["experience_found"],
            "required_match_%": round(req_score * 100), "preferred_match_%": round(pref_score * 100),
            "skill_match_%": round(skill_score * 100, 1), "experience_score_%": round(exp_score * 100, 1),
            "text_similarity": round(sim[i], 3), "final_score": round(final * 100, 1),
            "missing_required": sorted(required - r["skills"]),
            "missing_preferred": sorted(preferred - r["skills"]),
        })
    out = pd.DataFrame(rows).sort_values("final_score", ascending=False).reset_index(drop=True)
    out.index += 1
    out.index.name = "rank"
    return out


def load_resume(file_name, text):
    return {
        "file": file_name,
        "name": get_candidate_name(text),
        "raw": text,
    }


def extract_uploaded_text(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        if reader.is_encrypted:
            raise ValueError(f"{uploaded_file.name} is password-protected.")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            raise ValueError(f"{uploaded_file.name} has no extractable text; scanned PDFs are not supported.")
        return text

    try:
        text = uploaded_file.getvalue().decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{uploaded_file.name} is not a UTF-8 text file.") from error
    if not text.strip():
        raise ValueError(f"{uploaded_file.name} is empty.")
    return text


def load_sample_data():
    sample_jd = Path("data/job_description.txt").read_text(encoding="utf-8")
    resumes = []
    for path in sorted(glob.glob("data/resumes/*.txt")):
        text = Path(path).read_text(encoding="utf-8")
        resumes.append(load_resume(Path(path).name, text))
    return sample_jd, resumes


st.set_page_config(page_title="AI Resume Screening System", page_icon="📄", layout="wide")
st.title("AI Resume Screening System")
st.warning(
    "This is a screening aid, not a hiring decision. Do not upload real people's resumes."
)

sample_jd, sample_resumes = load_sample_data()
if "use_sample_data" not in st.session_state:
    st.session_state.use_sample_data = False

if st.button("Try sample data"):
    st.session_state.use_sample_data = True
    st.session_state.job_description = sample_jd

if st.session_state.use_sample_data and st.button("Clear sample selection"):
    st.session_state.use_sample_data = False
    st.session_state.job_description = ""

job_description = st.text_area(
    "Paste the job description",
    key="job_description",
    placeholder="Include required skills, preferred skills, and experience requirements.",
    height=220,
)
uploaded_files = st.file_uploader(
    "Upload one or more .txt or .pdf resumes",
    type=["txt", "pdf"],
    accept_multiple_files=True,
)

if st.session_state.use_sample_data:
    st.caption("Sample job description and fictional resumes are selected.")

if st.button("Rank resumes", type="primary"):
    if not job_description.strip():
        st.info("Enter a job description before ranking resumes.")
    else:
        resumes = []
        try:
            if uploaded_files:
                for uploaded_file in uploaded_files:
                    text = extract_uploaded_text(uploaded_file)
                    resumes.append(load_resume(uploaded_file.name, text))
            elif st.session_state.use_sample_data:
                resumes = sample_resumes

            if resumes:
                df = pd.DataFrame(resumes)
                df["clean"] = df["raw"].apply(clean_text)
                df["skills"] = df["raw"].apply(extract_skills)
                df["reported_years"] = df["raw"].apply(get_years)
                df["experience_found"] = df["reported_years"].notna()
                df["years"] = df["reported_years"].fillna(0).astype(int)
                ranked = rank_candidates(df, job_description)
        except (PdfReadError, ValueError) as error:
            st.error(f"Could not process the selected resumes or job description: {error}")
        else:
            if not resumes:
                st.info("Upload at least one .txt or .pdf resume, or select Try sample data.")
            else:
                required_missing = ranked["missing_required"].apply(
                    lambda skills: ", ".join(skills) if skills else "None"
                )
                preferred_missing = ranked["missing_preferred"].apply(
                    lambda skills: ", ".join(skills) if skills else "None"
                )
                display = pd.DataFrame({
                    "Rank": ranked.index,
                    "Name": ranked["name"],
                    "File": ranked["file"],
                    "Final score": ranked["final_score"],
                    "Skill match": ranked["skill_match_%"],
                    "TF-IDF similarity": ranked["text_similarity"],
                    "Work experience": [
                        f"{years} {'year' if years == 1 else 'years'}" if found else "Not found"
                        for years, found in zip(ranked["years"], ranked["experience_found"])
                    ],
                    "Experience score": ranked["experience_score_%"],
                    "Missing skills": [
                        f"Required: {required}; Preferred: {preferred}"
                        for required, preferred in zip(required_missing, preferred_missing)
                    ],
                })
                st.dataframe(display, hide_index=True, width="stretch")
                st.download_button(
                    "Download ranked results as CSV",
                    data=display.to_csv(index=False).encode("utf-8"),
                    file_name="ranked_candidates.csv",
                    mime="text/csv",
                )
