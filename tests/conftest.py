import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.data_preprocessor import prepare_features
from src.models.model import ModelArtifact, build_model
from src.utils.config import load_settings


@pytest.fixture(scope="session")
def model_settings(tmp_path_factory):
    settings = load_settings()
    settings = settings.model_copy(update={
        "model_path": tmp_path_factory.mktemp("model") / "test.joblib",
        "regressor": settings.regressor.model_copy(update={"max_iter": 3, "min_samples_leaf": 2}),
    })
    houses = pd.DataFrame({
        "OverallQual": [4, 5, 6, 7, 8, 9] * 4,
        "GrLivArea": np.arange(1200, 1680, 20),
        "YearBuilt": np.arange(1990, 2014),
        "Neighborhood": ["NAmes", "CollgCr"] * 12,
        "1stFlrSF": np.arange(1000, 1480, 20),
    })
    estimator = build_model(settings).fit(prepare_features(houses), np.arange(120000, 168000, 2000))
    joblib.dump(ModelArtifact(estimator, "test-run"), settings.model_path)
    return settings
