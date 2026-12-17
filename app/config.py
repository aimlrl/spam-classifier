import os

from pathlib import Path


class Settings:

    APP_NAME = "Spam Classification API"

    APP_VERSION = "1.0.0"

    MODEL_PATH = Path(
        os.getenv(
            "MODEL_PATH",
            "artifacts/spam_classifier.joblib"
        )
    )

    SPAM_THRESHOLD = float(
        os.getenv("SPAM_THRESHOLD", "0.5")
    )

    MAX_TEXT_LENGTH = int(
        os.getenv("MAX_TEXT_LENGTH", "10000")
    )

    MAX_BATCH_SIZE = int(
        os.getenv("MAX_BATCH_SIZE", "100")
    )


settings = Settings()
