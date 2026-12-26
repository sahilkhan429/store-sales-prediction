
import logging
from pathlib import Path

# Create logs directory
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "prediction.log"

# Configure logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True
)

logger = logging.getLogger(__name__)


def log_prediction(prediction):
    logger.info(
        "Prediction successful. Predicted units sold: %.2f",
        prediction
    )


def log_error(error):
    logger.error("Prediction failed: %s", error)
