from pydantic import BaseModel, Field, field_validator

from app.config import settings


class PredictionRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_TEXT_LENGTH,
        description="Text message to classify"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Text cannot be empty or contain only whitespace."
            )

        return value


class PredictionResponse(BaseModel):

    text: str

    prediction: str

    is_spam: bool

    spam_probability: float

    ham_probability: float

    model_version: str


class BatchPredictionRequest(BaseModel):

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_BATCH_SIZE
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values):

        validated = []

        for value in values:

            value = value.strip()

            if not value:
                raise ValueError(
                    "Batch cannot contain empty messages."
                )

            if len(value) > settings.MAX_TEXT_LENGTH:
                raise ValueError(
                    "A message exceeds the maximum allowed length."
                )

            validated.append(value)

        return validated


class BatchPredictionResponse(BaseModel):

    predictions: list[PredictionResponse]

    total_records: int
