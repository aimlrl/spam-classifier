import logging
import joblib

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.config import settings

from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)


# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Global Model Reference
# --------------------------------------------------

model = None

MODEL_VERSION = "1.0.0"


# --------------------------------------------------
# Load Model
# --------------------------------------------------

def load_model():

    global model

    model_path = Path(settings.MODEL_PATH)

    if not model_path.exists():

        raise RuntimeError(
            f"Model artifact not found: {model_path}"
        )

    logger.info("Loading ML model...")

    model = joblib.load(model_path)

    # Validate that the expected pipeline components exist
    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "Loaded model does not support predict_proba."
        )

    if not hasattr(model, "classes_"):
        raise RuntimeError(
            "Loaded model does not expose classes_."
        )

    if set(model.classes_) != {"spam", "ham"}:
        raise RuntimeError(
            f"Unexpected model classes: {model.classes_}"
        )

    logger.info("ML model loaded successfully.")

    logger.info(
        "Model classes: %s",
        model.classes_
    )


# --------------------------------------------------
# Application Lifespan
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Startup
    load_model()

    yield

    # Shutdown
    logger.info("Shutting down Spam Classification API.")


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(

    title=settings.APP_NAME,

    version=settings.APP_VERSION,

    description="Production-oriented Spam Classification API",

    lifespan=lifespan
)


# --------------------------------------------------
# Health Endpoint
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running"
    }


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Readiness Check
# --------------------------------------------------

@app.get("/ready")
def readiness():

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    return {
        "status": "ready",
        "model_loaded": True,
        "model_version": MODEL_VERSION
    }


# --------------------------------------------------
# Prediction Logic
# --------------------------------------------------

def predict_single(text: str):

    if model is None:

        raise RuntimeError(
            "Model is not available."
        )

    # Predict class probabilities
    probabilities = model.predict_proba([text])[0]

    classes = list(model.classes_)

    # Find the probability corresponding to each class
    probability_dict = dict(
        zip(classes, probabilities)
    )

    spam_probability = float(
        probability_dict["spam"]
    )

    ham_probability = float(
        probability_dict["ham"]
    )

    # Apply configurable threshold
    is_spam = (
        spam_probability >= settings.SPAM_THRESHOLD
    )

    prediction = (
        "spam" if is_spam else "ham"
    )

    return PredictionResponse(

        text=text,

        prediction=prediction,

        is_spam=is_spam,

        spam_probability=round(
            spam_probability,
            6
        ),

        ham_probability=round(
            ham_probability,
            6
        ),

        model_version=MODEL_VERSION
    )


# --------------------------------------------------
# Single Prediction Endpoint
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    try:

        logger.info(
            "Received prediction request."
        )

        result = predict_single(request.text)

        logger.info(
            "Prediction completed: %s",
            result.prediction
        )

        return result

    except Exception as e:

        logger.exception(
            "Prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error."
        ) from e


# --------------------------------------------------
# Batch Prediction Endpoint
# --------------------------------------------------

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
def predict_batch(
    request: BatchPredictionRequest
):

    try:

        if model is None:

            raise HTTPException(
                status_code=503,
                detail="Model is not available."
            )

        texts = request.texts

        # Perform batch inference in a single model call
        probabilities = model.predict_proba(texts)

        classes = list(model.classes_)

        spam_index = classes.index("spam")

        results = []

        for text, probability in zip(
            texts,
            probabilities
        ):

            spam_probability = float(
                probability[spam_index]
            )

            ham_probability = 1.0 - spam_probability

            is_spam = (
                spam_probability >= settings.SPAM_THRESHOLD
            )

            results.append(
                PredictionResponse(

                    text=text,

                    prediction=(
                        "spam" if is_spam else "ham"
                    ),

                    is_spam=is_spam,

                    spam_probability=round(
                        spam_probability,
                        6
                    ),

                    ham_probability=round(
                        ham_probability,
                        6
                    ),

                    model_version=MODEL_VERSION
                )
            )

        return BatchPredictionResponse(

            predictions=results,

            total_records=len(results)
        )

    except HTTPException:
        raise

    except Exception as e:

        logger.exception(
            "Batch prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Internal batch prediction error."
        ) from e
