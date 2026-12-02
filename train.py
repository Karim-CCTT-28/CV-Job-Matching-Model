import os
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import prepare_enhanced_splits
from karim_model import KarimLinearRegression
from split import load_raw_data, split_matches_by_candidate

from sklearn.ensemble import HistGradientBoostingRegressor


def compare_nonlinear_benchmark(X_train, y_train, X_val, y_val, X_test, y_test):
    print("\n=== Step 3: Non-Linear Benchmark (HistGradientBoostingRegressor) ===")
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=50,
        random_state=42,
    )
    hgb.fit(X_train, y_train)

    evaluate_predictions(y_val, hgb.predict(X_val), "Val - HistGradientBoosting")
    evaluate_predictions(y_test, hgb.predict(X_test), "TEST - HistGradientBoosting")
def evaluate_predictions(y_true, y_pred, name: str):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"[{name}] MAE: {mae:.6f} | RMSE: {rmse:.6f} | R2: {r2:.6f}")
    return {"model": name, "mae": mae, "rmse": rmse, "r2": r2}


def main():
    cv, job, matches = load_raw_data("data")
    train_df, val_df, test_df = split_matches_by_candidate(matches)

    X_train, y_train, X_val, y_val, X_test, y_test, artifacts = prepare_enhanced_splits(
        cv, job, train_df, val_df, test_df
    )
    feature_names = artifacts["feature_names"]

    print("=== Step 1: Validation Comparison (Cleaned Features + KarimLinearRegression) ===")
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    evaluate_predictions(y_val, dummy.predict(X_val), "Dummy (Mean)")

    candidates = [
        (
            "KarimLR(lr=0.05, l2=0.0)",
            KarimLinearRegression(learning_rate=0.05, n_iters=250, batch_size=1024, l2_reg=0.0),
        ),
        (
            "KarimLR(lr=0.05, l2=1.0)",
            KarimLinearRegression(learning_rate=0.05, n_iters=250, batch_size=1024, l2_reg=1.0),
        ),
        (
            "KarimLR(lr=0.05, l2=10.0)",
            KarimLinearRegression(learning_rate=0.05, n_iters=250, batch_size=1024, l2_reg=10.0),
        ),
        (
            "KarimLR(lr=0.05, l2=100.0)",
            KarimLinearRegression(learning_rate=0.05, n_iters=250, batch_size=1024, l2_reg=100.0),
        ),
    ]

    best_name = None
    best_model = None
    best_val_rmse = float("inf")

    for name, model in candidates:
        model.fit(X_train, y_train)
        metrics = evaluate_predictions(y_val, model.predict(X_val), name)
        print(f"   Loss: {model.loss_history_[0]:.6f} -> {model.loss_history_[-1]:.6f}")
        if metrics["rmse"] < best_val_rmse:
            best_val_rmse = metrics["rmse"]
            best_name = name
            best_model = model

    print(f"\nBest model on Validation: {best_name}")

    print("\n=== Feature Coefficients (Scaled) ===")
    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coef": best_model.coef_,
    }).sort_values("coef", key=abs, ascending=False)
    print(coef_df.to_string(index=False))

    print("\n=== Step 2: Final Evaluation on Hold-Out Test Set ===")
    test_preds = best_model.predict(X_test)
    evaluate_predictions(y_test, test_preds, f"TEST - {best_name}")

    residuals = y_test - test_preds
    print(
        f"Test Residuals -> Mean: {residuals.mean():.6f} | "
        f"Std: {residuals.std():.6f} | "
        f"95th pct abs error: {np.percentile(np.abs(residuals), 95):.6f}"
    )

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "scaler": artifacts["scaler"],
            "tfidf_encoders": artifacts["tfidf_encoders"],
            "feature_names": feature_names,
        },
        "artifacts/karim_cv_job_linear_model.joblib",
    )
    print("\nSaved model to: artifacts/karim_cv_job_linear_model.joblib")
    print("compare_nonlinear_benchmark\n")
    compare_nonlinear_benchmark(X_train, y_train, X_val, y_val, X_test, y_test)


if __name__ == "__main__":
    
    main()