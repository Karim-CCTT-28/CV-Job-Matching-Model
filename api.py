from db import init_db
from db import get_job_by_id, show_jobs
import pymysql
from db import get_connection
import extract_cv
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from fastapi.responses import FileResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request

templates = Jinja2Templates(directory="templates")

app = FastAPI(title="Karim CV-Job Matching API (PDF + OCR)", version="1.1.0")


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


@app.get("/info")
def info(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="info.html"
    )


@app.get("/assets/actual_vs_predicted.png")
def actual_vs_predicted_chart():
    chart_path = Path(__file__).resolve().parent / "artifacts" / "actual_vs_predicted.png"
    if not chart_path.is_file():
        raise HTTPException(status_code=404, detail="Evaluation chart not found.")
    return FileResponse(chart_path, media_type="image/png")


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
feature_names = bundle["feature_names"]


@app.get("/jobs")
def list_jobs():
    try:
        init_db()
        return show_jobs()
    except pymysql.MySQLError as exc:
        raise HTTPException(status_code=500, detail=f"MariaDB error: {exc}")


@app.get("/jobs/{job_id}")
def get_job(job_id: int):
    try:
        job = get_job_by_id(job_id)
    except pymysql.MySQLError as exc:
        raise HTTPException(status_code=500, detail=f"MariaDB error: {exc}")

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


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

    uploaded_cvs = []
    for pdf_file in cvs_files:
        if not (pdf_file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File '{pdf_file.filename}' is not a PDF.")
        uploaded_cvs.append((pdf_file.filename or "cv.pdf", await pdf_file.read()))

    cv, X, extraction_methods = extract_cv.extract_uploaded_cv_features(
        uploaded_cvs,
        job_title,
        category,
        years_required,
        clean_skills,
        education_text,
        job_text,
        job_embedding,
    )
    X = X.loc[:, feature_names]
    X_scaled = scaler.transform(X.to_numpy(dtype=np.float64))
    preds = model.predict(X_scaled)

    rows_out = []
    for idx, (_, cv_row) in enumerate(cv.iterrows()):
        rows_out.append({
            "candidate_file": cv_row["candidate_file"],
            "extraction_methods": extraction_methods[idx],
            "extracted_skills": cv_row["extracted_skills"],
            "years_experience": cv_row["years_experience"],
            "features": {
                name: round(float(value), 4)
                for name, value in X.iloc[idx].items()
            },
        })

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


from pydantic import BaseModel


class JobPayload(BaseModel):
    job_title: str
    category: str = ""
    years_required: float = 0.0
    clean_skills: str = ""
    education_text: str = ""
    job_text: str = ""




@app.post("/save-job")
def save_job(payload: JobPayload):
    title = payload.job_title.strip()
    cat = payload.category.strip().upper()
    skills_str = ", ".join(sorted(extract_cv._parse_skills_set(payload.clean_skills)))
    edu_str = payload.education_text.strip()
    desc_str = payload.job_text.strip()
    yrs_req = float(payload.years_required or 0.0)

    if not title:
        raise HTTPException(status_code=400, detail="Job title is required.")

    init_db()

    try:
        with get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO jobs (
                        job_title,
                        category,
                        years_required,
                        clean_skills,
                        education_text,
                        job_text
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        title,
                        cat,
                        yrs_req,
                        skills_str,
                        edu_str,
                        desc_str,
                    ),
                )
                job_id = cursor.lastrowid
            conn.commit()
    except pymysql.MySQLError as exc:
        raise HTTPException(status_code=500, detail=f"MariaDB error: {exc}")

    return {
        "status": "saved",
        "job_id": job_id,
        "job_title": title,
        "category": cat,
        "clean_skills": skills_str,
        "message": f"Job '{title}' saved to MariaDB.",
    }

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )