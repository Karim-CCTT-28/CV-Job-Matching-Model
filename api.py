import ast
from io import BytesIO
import json
import re
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from pypdf import PdfReader
import pypdfium2 as pdfium
import pytesseract
from fastapi.templating import Jinja2Templates
from fastapi import Request

templates = Jinja2Templates(directory="templates")

app = FastAPI(title="Karim CV-Job Matching API (PDF + OCR)", version="1.1.0")

from fastapi import Request

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACT_PATH = "artifacts/karim_cv_job_linear_model.joblib"
bundle = joblib.load(ARTIFACT_PATH)
model = bundle["model"]
scaler = bundle["scaler"]
encoders = bundle["tfidf_encoders"]
feature_names = bundle["feature_names"]

_embedder = None

COMMON_SKILLS = {
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "mysql",
    "postgresql", "mongodb", "docker", "kubernetes", "git", "linux", "fastapi",
    "django", "flask", "react", "node.js", "machine learning", "deep learning",
    "nlp", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "aws",
    "azure", "gcp", "excel", "power bi", "tableau", "html", "css", "rest api",
}

from contextlib import asynccontextmanager
from fastapi import FastAPI

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer("all-mpnet-base-v2")
    return _embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_embedder()
    yield


def extract_text_from_pdf(pdf_bytes: bytes, ocr_lang: str = "eng+ara") -> tuple[str, list[str]]:
    """Extracts text per page using direct PDF text first, falling back to OCR."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    page_texts: list[str] = []
    methods: list[str] = []

    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) >= 25:
            page_texts.append(text)
            methods.append(f"page_{idx+1}:text")
        else:
            bitmap = pdf_doc[idx].render(scale=2.0)
            pil_image = bitmap.to_pil()
            try:
                ocr_text = pytesseract.image_to_string(pil_image, lang=ocr_lang).strip()
            except pytesseract.TesseractError:
                ocr_text = pytesseract.image_to_string(pil_image, lang="eng").strip()
            page_texts.append(ocr_text)
            methods.append(f"page_{idx+1}:ocr")

    return "\n".join(t for t in page_texts if t).strip(), methods


def parse_cv_fields_from_text(text: str, filename: str) -> dict:
    """Extracts structured CV fields from raw text (direct or OCR)."""
    lower = text.lower()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    exp_matches = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", lower)
    if not exp_matches:
        exp_matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:سنوات|سنة)\b", lower)
    years_exp = max((float(x) for x in exp_matches), default=0.0)

    found_skills = sorted({sk for sk in COMMON_SKILLS if re.search(rf"\b{re.escape(sk)}\b", lower)})

    target_pos = ""
    for ln in lines[:6]:
        if len(ln) <= 80 and "@" not in ln and "http" not in ln.lower():
            target_pos = ln
            break

    edu_lines = [
        ln for ln in lines
        if any(k in ln.lower() for k in ("bachelor", "master", "phd", "bsc", "msc", "university", "college", "بكالوريوس", "ماجستير", "جامعة"))
    ]
    education_text = " | ".join(edu_lines[:3])

    return {
        "candidate_id": filename,
        "target_position": target_pos,
        "inferred_category": "",
        "years_experience": years_exp,
        "clean_skills": found_skills,
        "education_text": education_text,
        "resume_text": text,
    }


def _parse_embedding(val, fallback_text: str = "") -> np.ndarray:
    if val is not None and not (isinstance(val, float) and np.isnan(val)):
        if isinstance(val, np.ndarray):
            return val.astype(np.float32)
        if isinstance(val, list):
            return np.array(val, dtype=np.float32)
        s = str(val).strip()
        if s:
            return np.array(ast.literal_eval(s), dtype=np.float32)

    if fallback_text:
        emb = get_embedder().encode([fallback_text], normalize_embeddings=False)[0]
        return np.asarray(emb, dtype=np.float32)

    return np.zeros(768, dtype=np.float32)


def _parse_skills_set(val) -> set:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    if isinstance(val, (list, set, tuple)):
        items = val
    else:
        s = str(val).strip()
        if not s:
            return set()
        try:
            parsed = json.loads(s)
            items = parsed if isinstance(parsed, list) else [x.strip() for x in s.split(",")]
        except Exception:
            items = [x.strip() for x in s.split(",")]
    return {str(x).strip().lower() for x in items if str(x).strip()}


def _tokenize_simple(text: str) -> set:
    if not text:
        return set()
    tokens = re.findall(r"[a-z0-9\+\#]+", str(text).lower())
    stopwords = {"and", "or", "the", "of", "in", "to", "a", "for", "with", "on", "at", "by"}
    return {t for t in tokens if len(t) > 1 and t not in stopwords}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _tfidf_cosine(vec_a, vec_b) -> float:
    val = vec_a.multiply(vec_b).sum()
    return float(np.asarray(val).ravel()[0])


def compute_features_for_cv(cv_row: dict, job_data: dict) -> dict:
    cv_skills = _parse_skills_set(cv_row.get("clean_skills"))
    job_skills = job_data["skills"]

    inter_s = len(cv_skills & job_skills)
    union_s = len(cv_skills | job_skills)
    job_skill_cov = (inter_s / len(job_skills)) if len(job_skills) > 0 else 0.0
    skill_jaccard = (inter_s / union_s) if union_s > 0 else 0.0

    exp = float(cv_row.get("years_experience") or 0.0)
    req = job_data["years_required"]
    exp_ratio_capped = min(exp / req, 1.0) if req > 0 else 1.0
    exp_shortfall = max(req - exp, 0.0)

    cv_cat = str(cv_row.get("inferred_category") or "").strip().upper()
    same_category = 1.0 if (cv_cat and cv_cat == job_data["category"]) else 0.0

    pos_str = str(cv_row.get("target_position") or "").strip()
    pos_tok = _tokenize_simple(pos_str)
    t_union = len(pos_tok | job_data["title_tokens"])
    title_jaccard = (len(pos_tok & job_data["title_tokens"]) / t_union) if t_union > 0 else 0.0

    edu_cv_str = str(cv_row.get("education_text") or "").strip()
    edu_cv_tok = _tokenize_simple(edu_cv_str)
    e_union = len(edu_cv_tok | job_data["edu_tokens"])
    edu_jaccard = (len(edu_cv_tok & job_data["edu_tokens"]) / e_union) if e_union > 0 else 0.0

    resume_str = str(cv_row.get("resume_text") or "").strip()
    cv_full = f"{pos_str} {edu_cv_str} {resume_str}".lower()

    cv_emb = _parse_embedding(cv_row.get("embedding"), fallback_text=cv_full)
    emb_cosine_sim = _cosine_sim(cv_emb, job_data["emb"])

    skill_tfidf_sim = _tfidf_cosine(
        encoders["skill"].transform([" ".join(sorted(cv_skills))]),
        job_data["skill_tfidf"],
    )
    title_tfidf_sim = _tfidf_cosine(
        encoders["title"].transform([pos_str.lower()]),
        job_data["title_tfidf"],
    )
    text_tfidf_sim = _tfidf_cosine(
        encoders["text"].transform([cv_full]),
        job_data["text_tfidf"],
    )

    return {
        "emb_cosine_sim": emb_cosine_sim,
        "text_tfidf_sim": text_tfidf_sim,
        "skill_tfidf_sim": skill_tfidf_sim,
        "job_skill_cov": job_skill_cov,
        "skill_jaccard": skill_jaccard,
        "title_tfidf_sim": title_tfidf_sim,
        "title_jaccard": title_jaccard,
        "edu_jaccard": edu_jaccard,
        "exp_ratio_capped": exp_ratio_capped,
        "exp_shortfall": exp_shortfall,
        "same_category": same_category,
    }


@app.post("/match")
async def match_pdfs_to_job(
    job_title: str = Form(...),
    category: str = Form(""),
    years_required: float = Form(0.0),
    clean_skills: str = Form(""),
    education_text: str = Form(""),
    job_text: str = Form(""),
    job_embedding: Optional[str] = Form(None),
    cvs_files: list[UploadFile] = File(...),
):
    if not cvs_files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF CV.")

    job_skills = _parse_skills_set(clean_skills)
    job_full = f"{job_title} {education_text} {job_text}".lower()
    job_data = {
        "title": job_title.strip(),
        "category": category.strip().upper(),
        "years_required": float(years_required or 0.0),
        "skills": job_skills,
        "title_tokens": _tokenize_simple(job_title),
        "edu_tokens": _tokenize_simple(education_text),
        "emb": _parse_embedding(job_embedding, fallback_text=job_full),
        "skill_tfidf": encoders["skill"].transform([" ".join(sorted(job_skills))]),
        "title_tfidf": encoders["title"].transform([job_title.strip().lower()]),
        "text_tfidf": encoders["text"].transform([job_full]),
    }

    rows_out = []
    feat_matrix = []

    for pdf_file in cvs_files:
        if not (pdf_file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File '{pdf_file.filename}' is not a PDF.")

        pdf_bytes = await pdf_file.read()
        raw_text, methods = extract_text_from_pdf(pdf_bytes)
        cv_dict = parse_cv_fields_from_text(raw_text, pdf_file.filename or "cv.pdf")
        feats = compute_features_for_cv(cv_dict, job_data)
        feat_matrix.append([feats[col] for col in feature_names])

        rows_out.append({
            "candidate_file": pdf_file.filename,
            "extraction_methods": methods,
            "extracted_skills": sorted(_parse_skills_set(cv_dict["clean_skills"])),
            "years_experience": cv_dict["years_experience"],
            "features": {k: round(float(v), 4) for k, v in feats.items()},
        })

    X_scaled = scaler.transform(np.asarray(feat_matrix, dtype=np.float64))
    preds = model.predict(X_scaled)

    for item, score in zip(rows_out, preds):
        item["predicted_score"] = round(float(score), 6)

    rows_out.sort(key=lambda x: x["predicted_score"], reverse=True)
    for rank, item in enumerate(rows_out, start=1):
        item["rank"] = rank

    return {
        "job_title": job_title,
        "total_cvs": len(rows_out),
        "rankings": rows_out,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )