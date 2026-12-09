import json
import os
import tempfile
import warnings
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

CLEAN_DATA_PATH = os.path.join("cleaned_data", "medical_insurance_clean.csv")
MODELS_DIR = "models"
EXPERIMENT_NAME = "Medical_Insurance_Cost_Prediction"
REGISTERED_MODEL_NAME = "Medical_Insurance_Best_Model"


def log_model_safely(pipe):
    """Logs sklearn pipeline to MLflow using cloudpickle to avoid skops errors."""
    try:
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            serialization_format="cloudpickle",
        )
        return True
    except Exception:
        try:
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format="cloudpickle",
            )
            return True
        except Exception:
            with tempfile.TemporaryDirectory() as tmpdir:
                pkl_path = os.path.join(tmpdir, "model.pkl")
                joblib.dump(pipe, pkl_path)
                mlflow.log_artifact(pkl_path, artifact_path="model")
            return False


def main():
    if not os.path.exists(CLEAN_DATA_PATH):
        print(f"Error: '{CLEAN_DATA_PATH}' not found! Please run 'python data_prep.py' first.")
        return

    print("1. Loading cleaned dataset...")
    df = pd.read_csv(CLEAN_DATA_PATH)

    numeric_features = [
        "age",
        "bmi",
        "children",
        "is_obese",
        "smoker_flag",
        "obese_smoker",
        "bmi_smoker",
        "age_smoker",
    ]
    categorical_features = ["sex", "smoker", "region", "bmi_category"]

    X = df[numeric_features + categorical_features]
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    models = {
        "Linear Regression": (
            LinearRegression(),
            {"fit_intercept": True},
        ),
        "Ridge Regression": (
            Ridge(alpha=1.0),
            {"alpha": 1.0},
        ),
        "Decision Tree": (
            DecisionTreeRegressor(max_depth=6, min_samples_split=10, random_state=42),
            {"max_depth": 6, "min_samples_split": 10},
        ),
        "Random Forest": (
            RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
            {"n_estimators": 200, "max_depth": 8},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42),
            {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
        ),
        "XGBoost": (
            XGBRegressor(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective="reg:squarederror",
            ),
            {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
        ),
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    best_model_name = None
    best_pipeline = None
    best_r2 = -float("inf")
    best_rmse = float("inf")
    best_mae = float("inf")
    best_run_id = None
    best_residual_std = 0.0

    print("\n2. Training & logging 6 regression models with MLflow...\n")
    print(f"{'Model':<22} | {'RMSE':>10} | {'MAE':>10} | {'R2 Score':>10}")
    print("-" * 62)

    for name, (estimator, params) in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", estimator),
            ]
        )

        with mlflow.start_run(run_name=name) as run:
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae = float(mean_absolute_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))
            residual_std = float(np.std(y_test - y_pred))

            mlflow.log_param("model_name", name)
            mlflow.log_params(params)
            mlflow.log_metric("rmse", round(rmse, 2))
            mlflow.log_metric("mae", round(mae, 2))
            mlflow.log_metric("r2_score", round(r2, 4))

            log_model_safely(pipe)

            print(f"{name:<22} | {rmse:>10.2f} | {mae:>10.2f} | {r2:>10.4f}")

            results.append(
                {
                    "Model": name,
                    "RMSE": round(rmse, 2),
                    "MAE": round(mae, 2),
                    "R2_Score": round(r2, 4),
                    "MLflow_Run_ID": run.info.run_id,
                }
            )

            if r2 > best_r2:
                best_r2 = r2
                best_rmse = rmse
                best_mae = mae
                best_model_name = name
                best_pipeline = pipe
                best_run_id = run.info.run_id
                best_residual_std = residual_std

    print(f"\n3. Best Model Selected: {best_model_name} (R2: {best_r2:.4f}, RMSE: {best_rmse:.2f})")
    try:
        model_uri = f"runs:/{best_run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
        print(f"   Registered in MLflow Model Registry: '{REGISTERED_MODEL_NAME}' (Version {mv.version})")
    except Exception as e:
        print(f"   MLflow Registry note: {e}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "best_model.pkl"))

    results_df = pd.DataFrame(results).sort_values("R2_Score", ascending=False)
    results_df.to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)

    metadata = {
        "best_model_name": best_model_name,
        "r2_score": round(best_r2, 4),
        "rmse": round(best_rmse, 2),
        "mae": round(best_mae, 2),
        "residual_std": round(best_residual_std, 2),
        "mlflow_run_id": best_run_id,
        "registered_model_name": REGISTERED_MODEL_NAME,
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone! Saved best model and metrics in '{MODELS_DIR}/' and MLflow database in 'mlflow.db'.")


if __name__ == "__main__":
    main()