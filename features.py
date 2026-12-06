import ast
import json
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


# returns embedding as NumPy array of type float32 insted of float64
def _parse_embedding(val):
    if isinstance(val, np.ndarray):
        return val.astype(np.float32)
    return np.array(ast.literal_eval(val), dtype=np.float32)


# returns skills as Set type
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
                # convet Text to Python List
                parsed = ast.literal_eval(s)
                items = parsed if isinstance(parsed, list) else []
            except Exception:
                items = [x.strip() for x in s.split(",")]
    # {...} -> is a Set
    return {s.lower() for x in items if (s := str(x).strip())}


# Extracting key terms
def _tokenize_simple(text: str) -> set:
    if not text or (isinstance(text, float) and np.isnan(text)):
        return set()
    tokens = re.findall(r"[a-z0-9\+\#]+", str(text).lower())
    stopwords = {"and", "or", "the", "of", "in", "to", "a", "for", "with", "on", "at", "by"}
    return {t for t in tokens if len(t) > 1 and t not in stopwords}


def _cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    denom = np.clip(a_norm * b_norm, a_min=1e-12, a_max=None)
    similarity = np.sum(a * b, axis=1) / denom[:, 0]
    return similarity


def build_entity_lookup(cv: pd.DataFrame, job: pd.DataFrame):
    cv_lookup = {}
    for row in cv.itertuples(index=False):
        skills = _parse_skills_set(row.clean_skills)
        pos = str(row.target_position).strip() if pd.notna(row.target_position) else ""
        edu = str(row.education_text).strip() if pd.notna(row.education_text) else ""
        res = str(row.resume_text).strip() if pd.notna(row.resume_text) else ""
        cv_lookup[row.candidate_id] = {
            "emb": _parse_embedding(row.embedding),
            "skills": skills,
            "skills_str": " ".join(sorted(skills)),
            "exp": float(row.years_experience) if pd.notna(row.years_experience) else 0.0,
            "cat": str(row.inferred_category).strip().upper() if pd.notna(row.inferred_category) else "",
            "pos_tokens": _tokenize_simple(pos),
            "pos_str": pos.lower(),
            "edu_tokens": _tokenize_simple(edu),
            "edu_str": edu.lower(),
            "full_text": f"{pos} {edu} {res}".lower(),
        }

    job_lookup = {}
    for row in job.itertuples(index=False):
        skills = _parse_skills_set(row.clean_skills)
        title = str(row.job_title).strip() if pd.notna(row.job_title) else ""
        edu = str(row.education_text).strip() if pd.notna(row.education_text) else ""
        jtxt = str(row.job_text).strip() if pd.notna(row.job_text) else ""
        job_lookup[row.job_id] = {
            "emb": _parse_embedding(row.embedding),
            "skills": skills,
            "skills_str": " ".join(sorted(skills)),
            "req_exp": float(row.years_required) if pd.notna(row.years_required) else 0.0,
            "cat": str(row.category).strip().upper() if pd.notna(row.category) else "",
            "title_tokens": _tokenize_simple(title),
            "title_str": title.lower(),
            "edu_tokens": _tokenize_simple(edu),
            "edu_str": edu.lower(),
            "full_text": f"{title} {edu} {jtxt}".lower(),
        }

    return cv_lookup, job_lookup


def fit_tfidf_encoders(train_df: pd.DataFrame, cv_lookup: dict, job_lookup: dict):
    """Fits TF-IDF vectorizers ONLY on unique entities appearing in train_df."""

    # TF is the total number of times a word appears in a document divided by the total number of words in that document.
    # IDF is the logarithm of the total number of documents in the corpus divided by the number of documents in which the word appears.
    # if you forget U can watch this again (: https://youtu.be/rcovF6S1oFI?si=v-YDu_72d-cnQpg2
    
   
    train_cands = train_df["candidate_id"].unique()
    train_jobs = train_df["job_id"].unique()

    skill_corpus = (
        [cv_lookup[c]["skills_str"] for c in train_cands]
        + [job_lookup[j]["skills_str"] for j in train_jobs]
    )
    skill_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    skill_vec.fit(skill_corpus)

    title_corpus = (
        [cv_lookup[c]["pos_str"] for c in train_cands]
        + [job_lookup[j]["title_str"] for j in train_jobs]
    )
    title_pos_vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    title_pos_vec.fit(title_corpus)

    text_corpus = (
        [cv_lookup[c]["full_text"] for c in train_cands]
        + [job_lookup[j]["full_text"] for j in train_jobs]
    )
    text_vec = TfidfVectorizer(max_features=10000, stop_words="english", sublinear_tf=True)
    text_vec.fit(text_corpus)

    return {"skill": skill_vec, "title": title_pos_vec, "text": text_vec}


# Return TF IDF Matrix
def _precompute_entity_tfidf(cv_lookup: dict, job_lookup: dict, encoders: dict):
    cand_ids = list(cv_lookup.keys())
    job_ids = list(job_lookup.keys())

    # {'cand_00000' : 0 , 'cand_00001' : 1 , ..etc}
    cv_idx_map = {cid: i for i, cid in enumerate(cand_ids)}
    # {'3889758336' : 0 , ..etc}
    job_idx_map = {jid: i for i, jid in enumerate(job_ids)}

    # The maps above is link lookup row by it's vector in TFIDF matrix
    cv_tfidf = {
        "skill": encoders["skill"].transform([cv_lookup[c]["skills_str"] for c in cand_ids]),
        "title": encoders["title"].transform([cv_lookup[c]["pos_str"] for c in cand_ids]),
        "text": encoders["text"].transform([cv_lookup[c]["full_text"] for c in cand_ids]),
    }
    job_tfidf = {
        "skill": encoders["skill"].transform([job_lookup[j]["skills_str"] for j in job_ids]),
        "title": encoders["title"].transform([job_lookup[j]["title_str"] for j in job_ids]),
        "text": encoders["text"].transform([job_lookup[j]["full_text"] for j in job_ids]),
    }

    return cv_idx_map, job_idx_map, cv_tfidf, job_tfidf

def extract_enhanced_features(
    split_df: pd.DataFrame,
    cv_lookup: dict,
    job_lookup: dict,
    tfidf_cache: tuple,
) -> pd.DataFrame:
    n = len(split_df)
    cv_idx_map, job_idx_map, cv_tfidf, job_tfidf = tfidf_cache

    # Job Skill Coverage
    job_skill_cov = np.zeros(n, dtype=np.float32)
    
    # Skill Jaccard Similarity -> Jaccard Similarity = |A ∩ B| / |A ∪ B|
    skill_jaccard = np.zeros(n, dtype=np.float32)

    # Capped Experience Ratio
    exp_ratio_capped = np.zeros(n, dtype=np.float32)

    # Experience Shortfall
    exp_shortfall = np.zeros(n, dtype=np.float32)

    same_category = np.zeros(n, dtype=np.float32)
    title_jaccard = np.zeros(n, dtype=np.float32)
    edu_jaccard = np.zeros(n, dtype=np.float32)

    cv_embs = np.empty((n, 768), dtype=np.float32)
    job_embs = np.empty((n, 768), dtype=np.float32)

    c_indices = np.empty(n, dtype=np.int32)
    j_indices = np.empty(n, dtype=np.int32)

    for idx, row in enumerate(split_df.itertuples(index=False)):
        cid = row.candidate_id
        jid = row.job_id
        c = cv_lookup[cid]
        j = job_lookup[jid]


        # Value          Key : Value
        c_indices[idx] = cv_idx_map[cid]
        j_indices[idx] = job_idx_map[jid]

        
        cv_embs[idx] = c["emb"]
        job_embs[idx] = j["emb"]

        # Skills
        inter = len(c["skills"] & j["skills"])
        union = len(c["skills"] | j["skills"])
        n_job_s = len(j["skills"]) # Number of Job Skills
        job_skill_cov[idx] = (inter / n_job_s) if n_job_s > 0 else 0.0
        skill_jaccard[idx] = (inter / union) if union > 0 else 0.0

        exp = c["exp"]
        req = j["req_exp"]
        exp_ratio_capped[idx] = min(exp / req, 1.0) if req > 0 else 1.0
        exp_shortfall[idx] = max(req - exp, 0.0)

        same_category[idx] = 1.0 if (c["cat"] and c["cat"] == j["cat"]) else 0.0

        # Title / Position overlap
        t_inter = len(c["pos_tokens"] & j["title_tokens"])
        t_union = len(c["pos_tokens"] | j["title_tokens"])
        title_jaccard[idx] = (t_inter / t_union) if t_union > 0 else 0.0

        # Education overlap
        e_inter = len(c["edu_tokens"] & j["edu_tokens"])
        e_union = len(c["edu_tokens"] | j["edu_tokens"])
        edu_jaccard[idx] = (e_inter / e_union) if e_union > 0 else 0.0

    emb_sim = _cosine_similarity_matrix(cv_embs, job_embs)

    skill_tfidf_sim = np.asarray(
        cv_tfidf["skill"][c_indices].multiply(job_tfidf["skill"][j_indices]).sum(axis=1)
    ).ravel().astype(np.float32)

    title_tfidf_sim = np.asarray(
        cv_tfidf["title"][c_indices].multiply(job_tfidf["title"][j_indices]).sum(axis=1)
    ).ravel().astype(np.float32)

    text_tfidf_sim = np.asarray(
        cv_tfidf["text"][c_indices].multiply(job_tfidf["text"][j_indices]).sum(axis=1)
    ).ravel().astype(np.float32)

    return pd.DataFrame({
        "emb_cosine_sim": emb_sim,
        "text_tfidf_sim": text_tfidf_sim,
        "skill_tfidf_sim": skill_tfidf_sim,
        "title_tfidf_sim": title_tfidf_sim,
        "job_skill_cov": job_skill_cov,
        "skill_jaccard": skill_jaccard,
        "title_jaccard": title_jaccard,
        "edu_jaccard": edu_jaccard,
        "exp_ratio_capped": exp_ratio_capped,
        "exp_shortfall": exp_shortfall,
        "same_category": same_category,
    }, index=split_df.index)

def prepare_enhanced_splits(
    cv: pd.DataFrame,
    job: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    
    cv_lookup, job_lookup = build_entity_lookup(cv, job) 
    encoders = fit_tfidf_encoders(train_df, cv_lookup, job_lookup)
    tfidf_cache = _precompute_entity_tfidf(cv_lookup, job_lookup, encoders)

    X_train_raw = extract_enhanced_features(train_df, cv_lookup, job_lookup, tfidf_cache)
    X_val_raw = extract_enhanced_features(val_df, cv_lookup, job_lookup, tfidf_cache)
    X_test_raw = extract_enhanced_features(test_df, cv_lookup, job_lookup, tfidf_cache)

    y_train = train_df["final_score"].astype(np.float32).values
    y_val = val_df["final_score"].astype(np.float32).values
    y_test = test_df["final_score"].astype(np.float32).values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    # if we use fit_transform again -> Each group will use a different mean and standard deviation, so the data will not have the same scale.
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    feature_names = list(X_train_raw.columns)
    artifacts = {
        "scaler": scaler,
        "tfidf_encoders": encoders,
        "feature_names": feature_names,
    }

    X_train_raw['final_score'] = y_train
    X_val_raw['final_score'] = y_val
    X_test_raw['final_score'] = y_test
   
    return X_train, y_train, X_val, y_val, X_test, y_test, artifacts