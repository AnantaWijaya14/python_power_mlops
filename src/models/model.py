from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data.data_preprocessor import build_preprocessor, prepare_features
from src.utils.config import Settings


def build_model(settings: Settings) -> TransformedTargetRegressor:
    pipeline = Pipeline([
        ("preprocess", build_preprocessor()),
        ("regressor", HistGradientBoostingRegressor(
            **settings.regressor.model_dump(),
            random_state=settings.random_state,
            early_stopping=False,
        )),
    ])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


@dataclass(frozen=True)
class ModelArtifact:
    estimator: TransformedTargetRegressor
    run_id: str

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        prices = self.estimator.predict(prepare_features(frame))
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("The estimator returned invalid prices")
        return prices


def load_model(path: Path) -> ModelArtifact:
    artifact = joblib.load(path)
    if not isinstance(artifact, ModelArtifact) or not artifact.run_id:
        raise ValueError("Invalid house price model artifact")
    check_is_fitted(artifact.estimator)
    return artifact
