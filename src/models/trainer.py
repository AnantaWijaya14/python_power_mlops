import logging
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import mlflow
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.data_loader import load_dataset
from src.data.data_preprocessor import prepare_features
from src.data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from src.models.model import ModelArtifact, build_model
from src.utils.config import Settings, load_settings
from src.utils.logger import configure_logging


logger = logging.getLogger("src.models.trainer")


def evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "rmse": root_mean_squared_error(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
        "log_rmse": root_mean_squared_error(np.log(actual), np.log(predicted)),
    }


def train(settings: Settings) -> None:
    started = perf_counter()
    train_path = settings.data_dir / "train.csv"
    settings.model_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)

    with TemporaryDirectory(dir=settings.model_path.parent) as temporary_dir:
        staged_model = Path(temporary_dir) / settings.model_path.name
        with mlflow.start_run(run_name="hist-gradient-boosting") as run:
            run_id = run.info.run_id
            logger.info("training_started", extra={"fields": {"run_id": run_id}})
            data = load_dataset(train_path, training=True)
            features = prepare_features(data)
            target = data[TARGET].to_numpy()
            x_train, x_valid, y_train, y_valid = train_test_split(
                features, target, test_size=settings.validation_size, random_state=settings.random_state,
            )
            logger.info("preprocessing_prepared", extra={"fields": {
                "run_id": run_id, "training_rows": len(x_train), "validation_rows": len(x_valid),
                "numeric_features": len(NUMERIC_FEATURES),
                "categorical_features": len(CATEGORICAL_FEATURES),
                "missing_values": int(x_train.isna().sum().sum()),
            }})

            with train_path.open("rb") as source:
                dataset_sha = file_digest(source, "sha256").hexdigest()
            mlflow.log_params({
                "estimator": "HistGradientBoostingRegressor",
                "target_transform": "log1p",
                "random_state": settings.random_state,
                "validation_size": settings.validation_size,
                "train_rows": len(x_train),
                "validation_rows": len(x_valid),
                "refit_rows": len(data),
                "early_stopping": False,
                "train_dataset_sha256": dataset_sha,
                **settings.regressor.model_dump(),
            })
            mlflow.log_dict({
                "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
            }, "features.json")

            model = build_model(settings).fit(x_train, y_train)
            transformed = model.regressor_.named_steps["preprocess"].get_feature_names_out()
            logger.info("preprocessing_fitted", extra={"fields": {
                "run_id": run_id, "transformed_features": len(transformed),
            }})
            metrics = evaluate(y_valid, model.predict(x_valid))
            baseline = evaluate(y_valid, np.full(len(y_valid), np.median(y_train)))
            mlflow.log_metrics({**metrics, **{f"baseline_{key}": value for key, value in baseline.items()}})
            logger.info("training_evaluated", extra={"fields": {
                "run_id": run_id, **metrics, "baseline_rmse": baseline["rmse"],
            }})

            model.fit(features, target)
            joblib.dump(ModelArtifact(model, run_id), staged_model, compress=3)
            mlflow.log_artifact(str(staged_model), artifact_path="model")

        staged_model.replace(settings.model_path)

    logger.info("training_completed", extra={"fields": {
        "run_id": run_id, "duration_seconds": round(perf_counter() - started, 3),
        "model_path": str(settings.model_path), "refit_rows": len(data),
    }})


def main() -> int:
    settings = load_settings()
    configure_logging(settings.log_level)
    try:
        train(settings)
    except Exception:
        logger.exception("training_failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
