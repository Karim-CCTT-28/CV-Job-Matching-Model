import pandas as pd
from sklearn.model_selection import train_test_split


def load_raw_data(data_dir):
    cv = pd.read_csv(f"{data_dir}/cv.csv")
    job = pd.read_csv(f"{data_dir}/job.csv")
    matches = pd.read_csv(f"{data_dir}/matches.csv")[["candidate_id", "job_id", "final_score"]]
    return cv, job, matches


def split_matches_by_candidate(
    matches: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
):
    """
    set each candidate in a groub(train , valadtion , test) after this split matches rows by candidate
    """

    unique_candidates = matches["candidate_id"].unique().tolist()

    train_val_cands, test_cands = train_test_split(
        unique_candidates,
        test_size=test_size,
        random_state=random_state,
    )

    rel_val_size = val_size / (1.0 - test_size)

    train_cands, val_cands = train_test_split(
        train_val_cands,
        test_size=rel_val_size,
        random_state=random_state,
    )
    train_df = matches[matches["candidate_id"].isin(train_cands)].copy()
    val_df = matches[matches["candidate_id"].isin(val_cands)].copy()
    test_df = matches[matches["candidate_id"].isin(test_cands)].copy()

    return train_df, val_df, test_df