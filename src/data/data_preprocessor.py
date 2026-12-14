import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data.schema import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.reindex(columns=FEATURES)
    numeric = features.loc[:, list(NUMERIC_FEATURES)].apply(pd.to_numeric).astype(float)
    categorical = features.loc[:, list(CATEGORICAL_FEATURES)].astype("string")
    categorical = categorical.astype(object).where(categorical.notna(), np.nan)
    return pd.concat([numeric, categorical], axis=1)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            list(NUMERIC_FEATURES),
        ),
        (
            "categorical",
            make_pipeline(
                SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            list(CATEGORICAL_FEATURES),
        ),
    ])
