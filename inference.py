import ast
import json
import re
import joblib
import numpy as np
import pandas as pd


def _parse_embedding(val):
    if isinstance(val, np.ndarray):
        return val.astype(np.float32)
    return np.array(ast.literal_eval(val), dtype=np.float32)


def _parse_skills_set(val):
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
            items = parsed if isinstance(parsed, list) else []
        except Exception:
            try:
                parsed = ast.literal_eval(s)
                items = parsed if isinstance(parsed, list) else []
            except Exception:
                items = [x.strip() for x in s.split(",")]
    return {str(x).strip().lower() for x in items if str(x).strip()}


def _tokenize_simple(text: str) -> set:
    if not text or (isinstance(text, float) and np.isnan(text)):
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


class CVJobMatcher:
    def __init__(self, artifact_path: str = "artifacts/karim_cv_job_linear_model.joblib"):
        bundle = joblib.load(artifact_path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.encoders = bundle["tfidf_encoders"]
        self.feature_names = bundle["feature_names"]

    def predict_pair(self, cv_row: dict, job_row: dict) -> dict:
        cv_skills = _parse_skills_set(cv_row.get("clean_skills"))
        job_skills = _parse_skills_set(job_row.get("clean_skills"))

        inter_s = len(cv_skills & job_skills)
        union_s = len(cv_skills | job_skills)
        job_skill_cov = (inter_s / len(job_skills)) if len(job_skills) > 0 else 0.0
        skill_jaccard = (inter_s / union_s) if union_s > 0 else 0.0

        exp = float(cv_row.get("years_experience") or 0.0)
        req = float(job_row.get("years_required") or 0.0)
        exp_ratio_capped = min(exp / req, 1.0) if req > 0 else 1.0
        exp_shortfall = max(req - exp, 0.0)

        cv_cat = str(cv_row.get("inferred_category") or "").strip().upper()
        job_cat = str(job_row.get("category") or "").strip().upper()
        same_category = 1.0 if (cv_cat and cv_cat == job_cat) else 0.0

        pos_str = str(cv_row.get("target_position") or "").strip()
        title_str = str(job_row.get("job_title") or "").strip()
        pos_tok = _tokenize_simple(pos_str)
        title_tok = _tokenize_simple(title_str)
        t_union = len(pos_tok | title_tok)
        title_jaccard = (len(pos_tok & title_tok) / t_union) if t_union > 0 else 0.0

        edu_cv_tok = _tokenize_simple(str(cv_row.get("education_text") or ""))
        edu_job_tok = _tokenize_simple(str(job_row.get("education_text") or ""))
        e_union = len(edu_cv_tok | edu_job_tok)
        edu_jaccard = (len(edu_cv_tok & edu_job_tok) / e_union) if e_union > 0 else 0.0

        cv_emb = _parse_embedding(cv_row["embedding"])
        job_emb = _parse_embedding(job_row["embedding"])
        emb_cosine_sim = _cosine_sim(cv_emb, job_emb)

        cv_skills_str = " ".join(sorted(cv_skills))
        job_skills_str = " ".join(sorted(job_skills))
        skill_tfidf_sim = _tfidf_cosine(
            self.encoders["skill"].transform([cv_skills_str]),
            self.encoders["skill"].transform([job_skills_str]),
        )

        title_tfidf_sim = _tfidf_cosine(
            self.encoders["title"].transform([pos_str.lower()]),
            self.encoders["title"].transform([title_str.lower()]),
        )

        cv_full = f"{pos_str} {cv_row.get('education_text', '')} {cv_row.get('resume_text', '')}".lower()
        job_full = f"{title_str} {job_row.get('education_text', '')} {job_row.get('job_text', '')}".lower()
        text_tfidf_sim = _tfidf_cosine(
            self.encoders["text"].transform([cv_full]),
            self.encoders["text"].transform([job_full]),
        )

        raw_features = {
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

        x_df = pd.DataFrame([[raw_features[col] for col in self.feature_names]], columns=self.feature_names)
        x_scaled = self.scaler.transform(x_df)
        pred_score = float(self.model.predict(x_scaled)[0])

        return {
            "predicted_score": pred_score,
            "features": raw_features,
        }


if __name__ == "__main__":
    cv = pd.read_csv("data/cv.csv")
    job = pd.read_csv("data/job.csv")

    matcher = CVJobMatcher()
    result = matcher.predict_pair(cv.iloc[0].to_dict(), job.iloc[0].to_dict())
    print("Predicted final_score:", round(result["predicted_score"], 6))
    for k, v in result["features"].items():
        print(f"  {k}: {v:.4f}")