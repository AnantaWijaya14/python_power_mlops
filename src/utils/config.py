import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RegressorSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learning_rate: float = Field(gt=0)
    max_iter: int = Field(ge=1)
    max_leaf_nodes: int = Field(ge=2)
    min_samples_leaf: int = Field(ge=1)
    l2_regularization: float = Field(ge=0)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: Path
    model_path: Path
    experiment_name: str = Field(min_length=1)
    tracking_uri: str = Field(min_length=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    random_state: int = Field(ge=0, lt=2**32)
    validation_size: float = Field(gt=0, lt=1)
    regressor: RegressorSettings


def load_settings() -> Settings:
    with (PROJECT_ROOT / "config" / "settings.yaml").open(encoding="utf-8") as file:
        values = yaml.safe_load(file)

    overrides = {
        "data_dir": "HOUSE_PRICE_DATA_DIR",
        "model_path": "HOUSE_PRICE_MODEL_PATH",
        "tracking_uri": "MLFLOW_TRACKING_URI",
        "log_level": "HOUSE_PRICE_LOG_LEVEL",
    }
    for field, variable in overrides.items():
        if variable in os.environ:
            values[field] = os.environ[variable]

    for field in ("data_dir", "model_path"):
        values[field] = PROJECT_ROOT / Path(values[field]).expanduser()
    return Settings.model_validate(values)
