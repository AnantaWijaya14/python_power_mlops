from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StringConstraints, create_model

from src.data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


Measurement = Annotated[StrictFloat, Field(ge=0, le=1e9, allow_inf_nan=False)]
Category = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=80)]
Quality = Annotated[StrictInt, Field(ge=1, le=10)]
Year = Annotated[StrictInt, Field(ge=1800, le=2100)]

REQUIRED_FEATURES = {"OverallQual", "GrLivArea", "YearBuilt", "Neighborhood"}
EXAMPLE_HOUSE = {"OverallQual": 7, "GrLivArea": 1710, "YearBuilt": 2003, "Neighborhood": "CollgCr"}

feature_types = dict.fromkeys(NUMERIC_FEATURES, Measurement)
feature_types.update(dict.fromkeys(CATEGORICAL_FEATURES, Category))
feature_types.update({
    "OverallQual": Quality,
    "OverallCond": Quality,
    "YearBuilt": Year,
    "YearRemodAdd": Year,
    "YrSold": Year,
    "GrLivArea": Annotated[StrictFloat, Field(gt=0, le=1e9, allow_inf_nan=False)],
    "MoSold": Annotated[StrictInt, Field(ge=1, le=12)],
    "MSSubClass": Annotated[StrictInt, Field(ge=1, le=999)],
})

# Alias kolom yang dimulai dengan angka agar nama JSON tetap sama dengan CSV Kaggle.
feature_aliases = {"1stFlrSF": "first_floor", "2ndFlrSF": "second_floor", "3SsnPorch": "seasonal_porch"}
HouseFeatures = create_model(
    "HouseFeatures",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_HOUSE]}),
    **{
        feature_aliases.get(name, name): (
            feature_type if name in REQUIRED_FEATURES else feature_type | None,
            Field(... if name in REQUIRED_FEATURES else None, alias=name),
        )
        for name, feature_type in feature_types.items()
    },
)


class PredictionResponse(BaseModel):
    sale_price: float = Field(gt=0, allow_inf_nan=False)
    currency: Literal["USD"] = "USD"
    model_run_id: str


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str


class ErrorResponse(BaseModel):
    detail: str | list[ValidationIssue]
    request_id: str
