import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data.data_loader import load_dataset
from src.data.schema import ID, TARGET
from src.models.model import load_model
from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.logger import configure_logging


logger = logging.getLogger("src.models.predict")


def main() -> int:
    settings = load_settings()
    configure_logging(settings.log_level)
    parser = argparse.ArgumentParser(description="Predict sale prices from a Kaggle-format CSV")
    parser.add_argument("--input", type=Path, default=settings.data_dir / "test.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "submission.csv")
    args = parser.parse_args()

    try:
        data = load_dataset(args.input, training=False)
        model = load_model(settings.model_path)
        predictions = pd.DataFrame({ID: data[ID], TARGET: model.predict(data)})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temporary_dir:
            staged_output = Path(temporary_dir) / args.output.name
            predictions.to_csv(staged_output, index=False)
            staged_output.replace(args.output)
    except Exception:
        logger.exception("batch_prediction_failed")
        return 1

    logger.info("batch_prediction_completed", extra={"fields": {
        "run_id": model.run_id, "rows": len(predictions), "output": str(args.output),
    }})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
