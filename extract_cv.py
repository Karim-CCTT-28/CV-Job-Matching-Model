import json
import os
import re
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import List
import numpy as np
import pymupdf as fitz  
import pandas as pd
import features
import pypdfium2 as pdfium
import pytesseract
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2" 
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

SKILLS = pd.read_csv('data/unique_skills.csv')['skill'].dropna().astype(str).str.strip().tolist()

CATEGORIES = ['BUSINESS-DEVELOPMENT', 'FINANCE', 'HR', 'INFORMATION-TECHNOLOGY', 'SALES', 'UNKNOWN']

def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    pages_text = []
    for page in doc:
        text = page.get_text("text")
        if text:
            pages_text.append(text.strip())
    doc.close()
    full_text = "\n".join(pages_text)
    full_text = re.sub(r"\r\n", "\n", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    return full_text.strip()


def extract_skills(text: str) -> List[str]:
    text_lower = text.lower()
    found = []
    for skill in SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(list(dict.fromkeys(found)))


def extract_section(text: str, section_keywords: List[str], next_keywords: List[str]) -> str:
    sec_pat = "|".join(section_keywords)
    nxt_pat = "|".join(next_keywords)
    match = re.search(
        rf"(?im)^\s*(?:{sec_pat})\s*:?\s*$\n(.*?)(?=^\s*(?:{nxt_pat})\s*:?\s*$|\Z)",
        text,
        flags=re.DOTALL | re.MULTILINE,
    )
    if match:
        cleaned = re.sub(r"\s+", " ", match.group(1)).strip()
        return cleaned
    return ""


def estimate_years_experience(text: str) -> float:
    matches = re.findall(r"(?i)(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?experience", text)
    if matches:
        return round(max(float(x) for x in matches), 1)
    years = [int(y) for y in re.findall(r"\b(19[9]\d|20[0-2]\d)\b", text)]
    if len(years) >= 2:
        span = max(years) - min(years)
        if 0 < span <= 40:
            return float(span)
    return 1.0


def infer_category(text: str, skills: List[str]) -> str:
    t = text.lower()
    scores = {
        "INFORMATION-TECHNOLOGY": sum(k in t for k in ["software", "data", "hadoop", "spark", "python", "java", "cloud", "developer", "engineer"]),
        "FINANCE": sum(k in t for k in ["finance", "financial", "accounting", "audit", "tax", "budget", "investment", "ifrs"]),
        "SALES": sum(k in t for k in ["sales", "account executive", "quota", "pipeline", "b2b", "territory", "closing"]),
        "BUSINESS-DEVELOPMENT": sum(k in t for k in ["business development", "partnership", "growth", "strategy", "lead generation"]),
        "HR": sum(k in t for k in ["human resources", "recruitment", "talent", "onboarding", "payroll", "employee relations"]),
    }
    best_cat = max(scores, key=scores.get)
    return best_cat if scores[best_cat] > 0 else "UNKNOWN"


def infer_target_position(text: str, category: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:6]:
        if any(role in ln.lower() for role in ["engineer", "analyst", "developer", "manager", "scientist", "specialist", "consultant", "lead"]):
            if len(ln) <= 70:
                return ln
    defaults = {
        "INFORMATION-TECHNOLOGY": "Software Engineer",
        "FINANCE": "Financial Analyst",
        "SALES": "Sales Executive",
        "BUSINESS-DEVELOPMENT": "Business Development Associate",
        "HR": "HR Specialist",
        "UNKNOWN": "Specialist",
    }
    return defaults.get(category, "Specialist")


def get_embedding_str(text: str) -> str:
    vec = embed_model.encode([text], normalize_embeddings=True)[0].astype(np.float32)
    assert vec.shape[0] == 768, f"Expected 768 dims, got {vec.shape[0]}"
    return json.dumps(vec.tolist())



def build_cv_df(pdf_dir: str) -> pd.DataFrame:
    pdf_files = sorted([p for p in Path(pdf_dir).glob("*.pdf")])
    rows = []

    all_sections = [
        "objective", "summary", "profile", "skills", "technical skills",
        "education", "academic", "experience", "work experience", "employment",
        "projects", "certifications"
    ]

    for idx, pdf_path in enumerate(pdf_files):
        resume_text = extract_text_from_pdf(str(pdf_path))
        if not resume_text:
            continue

        skills = extract_skills(resume_text)
        clean_skills_str = ", ".join(skills)
        clean_skills_json_str = json.dumps(skills)

        edu_text = extract_section(resume_text, ["education", "academic"], all_sections)
        exp_text = extract_section(resume_text, ["experience", "work experience", "employment"], all_sections)
        yrs_exp = estimate_years_experience(resume_text)
        category = infer_category(resume_text, skills)
        target_pos = infer_target_position(resume_text, category)
        emb_str = get_embedding_str(resume_text)

        rows.append({
            "candidate_id": f"cand_{idx:05d}",
            "source_row": idx,
            "target_position": target_pos,
            "resume_text": resume_text,
            "clean_skills": clean_skills_str,
            "clean_skills_json": clean_skills_json_str,
            "education_text": edu_text if edu_text else "Not specified",
            "experience_text": exp_text if exp_text else "Not specified",
            "years_experience": yrs_exp,
            "inferred_category": category,
            "embedding": emb_str,
        })

    return pd.DataFrame(rows)

def _parse_skills_set(val) -> set:
    return features._parse_skills_set(val)


@lru_cache(maxsize=1)
def _load_training_entities() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load only the historical entities needed to fit the model's training encoders."""
    from split import split_matches_by_candidate

    matches = pd.read_csv("data/matches.csv", usecols=["candidate_id", "job_id", "final_score"])
    train_df, _, _ = split_matches_by_candidate(matches)
    candidate_ids = set(train_df["candidate_id"].unique())
    job_ids = set(train_df["job_id"].unique())

    cv_columns = [
        "candidate_id", "target_position", "resume_text", "clean_skills",
        "education_text", "years_experience", "inferred_category", "embedding",
    ]
    job_columns = [
        "job_id", "job_title", "category", "years_required", "clean_skills",
        "education_text", "job_text", "embedding",
    ]

    cv_parts = [
        chunk[chunk["candidate_id"].isin(candidate_ids)]
        for chunk in pd.read_csv("data/cv.csv", usecols=cv_columns, chunksize=5000)
        if chunk["candidate_id"].isin(candidate_ids).any()
    ]
    job_parts = [
        chunk[chunk["job_id"].isin(job_ids)]
        for chunk in pd.read_csv("data/job.csv", usecols=job_columns, chunksize=5000)
        if chunk["job_id"].isin(job_ids).any()
    ]

    return train_df, pd.concat(cv_parts, ignore_index=True), pd.concat(job_parts, ignore_index=True)


def extract_text_from_pdf_bytes(pdf_bytes: bytes, ocr_lang: str = "eng+ara") -> tuple[str, list[str]]:
    """Extract text from uploaded PDF bytes, using OCR for scanned pages."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    page_texts: list[str] = []
    methods: list[str] = []

    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) >= 25:
            page_texts.append(text)
            methods.append(f"page_{idx + 1}:text")
        else:
            image = pdf_doc[idx].render(scale=2.0).to_pil()
            try:
                text = pytesseract.image_to_string(image, lang=ocr_lang).strip()
            except pytesseract.TesseractError:
                text = pytesseract.image_to_string(image, lang="eng").strip()
            page_texts.append(text)
            methods.append(f"page_{idx + 1}:ocr")

    return "\n".join(text for text in page_texts if text).strip(), methods


def extract_uploaded_cv_features(
    uploaded_cvs: list[tuple[str, bytes]],
    job_title: str,
    category: str,
    years_required: float,
    clean_skills,
    education_text: str,
    job_text: str,
    job_embedding=None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[list[str]]]:
    """Extract uploaded CVs and return their enhanced features plus CV metadata."""
    all_sections = [
        "objective", "summary", "profile", "skills", "technical skills", "education",
        "academic", "experience", "work experience", "employment", "projects", "certifications",
    ]
    cv_rows = []
    extraction_methods = []

    for idx, (filename, pdf_bytes) in enumerate(uploaded_cvs):
        resume_text, methods = extract_text_from_pdf_bytes(pdf_bytes)
        skills = extract_skills(resume_text) if resume_text else []
        category_inferred = infer_category(resume_text, skills) if resume_text else "UNKNOWN"
        education = extract_section(resume_text, ["education", "academic"], all_sections)
        experience = extract_section(
            resume_text, ["experience", "work experience", "employment"], all_sections
        )
        cv_rows.append({
            "candidate_id": f"uploaded_{idx:05d}",
            "candidate_file": filename,
            "extracted_skills": skills,
            "target_position": infer_target_position(resume_text, category_inferred),
            "resume_text": resume_text,
            "clean_skills": ", ".join(skills),
            "clean_skills_json": json.dumps(skills),
            "education_text": education or "Not specified",
            "experience_text": experience or "Not specified",
            "years_experience": estimate_years_experience(resume_text),
            "inferred_category": category_inferred,
            "embedding": get_embedding_str(resume_text),
        })
        extraction_methods.append(methods)

    cv = pd.DataFrame(cv_rows)
    job_id = "__uploaded_job__"
    job_full_text = f"{job_title} {education_text} {job_text}".strip()
    job = pd.DataFrame([{
        "job_id": job_id,
        "job_title": job_title,
        "category": category,
        "years_required": float(years_required or 0.0),
        "clean_skills": clean_skills,
        "education_text": education_text,
        "job_text": job_text,
        "embedding": job_embedding if job_embedding else get_embedding_str(job_full_text),
    }])

    train_df, training_cv, training_job = _load_training_entities()
    cv_lookup, job_lookup = features.build_entity_lookup(
        pd.concat([training_cv, cv], ignore_index=True),
        pd.concat([training_job, job], ignore_index=True),
    )
    encoders = features.fit_tfidf_encoders(train_df, cv_lookup, job_lookup)
    tfidf_cache = features._precompute_entity_tfidf(cv_lookup, job_lookup, encoders)

    split_df = pd.DataFrame({
        "candidate_id": cv["candidate_id"].tolist(),
        "job_id": [job_id] * len(cv),
    })
    X = features.extract_enhanced_features(
        split_df,
        cv_lookup,
        job_lookup,
        tfidf_cache,
    )
    return cv, X, extraction_methods

if __name__ == "__main__":
    PDF_FOLDER = "./cvs_pdf"
    RAW_JOBS_FILE = "./raw_jobs.csv"
    OUT_DIR = "./pdf_to_csv"
    os.makedirs(OUT_DIR, exist_ok=True)

    cv_df = build_cv_df(PDF_FOLDER)


    cv_df.to_csv(f"{OUT_DIR}/cv.csv", index=False)
   

    print("Saved:", cv_df.shape)