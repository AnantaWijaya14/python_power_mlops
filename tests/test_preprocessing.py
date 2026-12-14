import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import load_dataset
from src.data.data_preprocessor import build_preprocessor, prepare_features
from src.data.schema import FEATURES, ID, TARGET
from src.utils.config import load_settings


def test_kaggle_schema_and_literal_category():
    data_dir = load_settings().data_dir
    train = load_dataset(data_dir / "train.csv", training=True)
    test = load_dataset(data_dir / "test.csv", training=False)
    assert list(train.columns) == [ID, *FEATURES, TARGET]
    assert list(test.columns) == [ID, *FEATURES]
    assert len(train) == 1460 and len(test) == 1459
    assert train["MasVnrType"].eq("None").any()
    assert train["Alley"].isna().any()


def test_training_requires_positive_target(tmp_path):
    path = tmp_path / "invalid.csv"
    row = dict.fromkeys(FEATURES, None) | {ID: 1, TARGET: -1}
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="finite, positive prices"):
        load_dataset(path, training=True)


def test_preprocessor_uses_training_median_and_handles_unseen_categories():
    training = prepare_features(pd.DataFrame({
        "LotFrontage": [10, 20, 90], "Neighborhood": ["NAmes", "CollgCr", None],
    }))
    prediction = prepare_features(pd.DataFrame([{"Neighborhood": "Unseen", "MSSubClass": 20}]))
    preprocessor = build_preprocessor().fit(training)
    transformed = preprocessor.transform(prediction)
    columns = list(preprocessor.get_feature_names_out())
    assert transformed[0, columns.index("numeric__LotFrontage")] == 20
    assert prediction.loc[0, "MSSubClass"] == "20"
    assert np.isfinite(transformed).all()
