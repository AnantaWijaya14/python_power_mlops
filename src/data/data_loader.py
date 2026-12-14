import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import CATEGORICAL_FEATURES, FEATURES, ID, TARGET


logger = logging.getLogger(__name__)


def load_dataset(path: Path, *, training: bool) -> pd.DataFrame:
    columns = [ID, *FEATURES, *([TARGET] if training else [])]
    frame = pd.read_csv(
        path,
        keep_default_na=False,
        na_values=["", "NA"],
        dtype={name: "string" for name in CATEGORICAL_FEATURES},
    )
    missing = sorted(set(columns) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(columns))
    if missing or unexpected:
        raise ValueError(f"{path.name}: missing columns {missing}, unexpected columns {unexpected}")
    if frame.empty or frame[ID].isna().any() or not frame[ID].is_unique:
        raise ValueError(f"{path.name}: expected rows with unique, non-null {ID} values")
    if training:
        prices = pd.to_numeric(frame[TARGET], errors="raise")
        if not np.isfinite(prices).all() or not prices.gt(0).all():
            raise ValueError(f"{path.name}: {TARGET} must contain finite, positive prices")
        frame[TARGET] = prices

    logger.info("dataset_loaded", extra={"fields": {
        "file": path.name, "rows": len(frame), "columns": len(columns),
    }})
    return frame[columns]
