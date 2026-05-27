"""
Hybrid Invoice Expense Classification API
Uses:
Primary -> TF-IDF + Logistic Regression
Fallback -> SentenceTransformer
Supports Unknown category
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import List
import logging

from train_model import HybridInvoiceClassifier

# ==================== LOGGING ====================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# ==================== GLOBAL MODEL ====================

hybrid_classifier = None

# ==================== LIFESPAN ====================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global hybrid_classifier

    try:

        logger.info(
            "Loading hybrid model..."
        )

        hybrid_classifier = (
            HybridInvoiceClassifier(
                "models"
            )
        )

        logger.info(
            "✓ Hybrid model loaded"
        )

    except Exception as e:

        logger.error(
            f"Model load failed: {e}"
        )

        raise

    yield

    logger.info(
        "Application shutdown"
    )

# ==================== APP ====================

app = FastAPI(
    title="Hybrid Invoice Classification API",
    description="""
Invoice Expense Classification

Primary:
TF-IDF + Logistic Regression

Fallback:
SentenceTransformer

Supports:
Logistics
Travel
Cloud/Software
Utilities
Office Supplies
Inventory
Unknown
""",
    version="2.0.0",
    lifespan=lifespan
)

# ==================== SCHEMAS ====================

class PredictionRequest(
    BaseModel
):

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000
    )

class PredictionResponse(
    BaseModel
):

    category: str

    confidence: float

class BatchPredictionRequest(
    BaseModel
):

    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=100
    )

class BatchPredictionResponse(
    BaseModel
):

    predictions: List[dict]

# ==================== HEALTH ====================

@app.get(
    "/health",
    tags=["Health"]
)

async def health():

    return {

        "status":
        "healthy",

        "model_loaded":
        hybrid_classifier
        is not None

    }

# ==================== SINGLE PREDICT ====================

@app.post(
    "/predict",
    response_model=
    PredictionResponse,

    tags=[
        "Prediction"
    ]
)

async def predict(
    request:
    PredictionRequest
):

    global hybrid_classifier

    if hybrid_classifier is None:

        raise HTTPException(
            status_code=500,
            detail=
            "Model not loaded"
        )

    try:

        result = (
            hybrid_classifier
            .predict(
                request.text
            )
        )

        return PredictionResponse(

            category=
            result[
                "category"
            ],

            confidence=
            round(
                float(
                    result[
                        "confidence"
                    ]
                ),
                4
            )

        )

    except Exception as e:

        logger.error(
            f"Prediction error: {e}"
        )

        raise HTTPException(

            status_code=500,

            detail=
            str(e)

        )

# ==================== BATCH PREDICT ====================

@app.post(
    "/predict-batch",

    response_model=
    BatchPredictionResponse,

    tags=[
        "Prediction"
    ]
)

async def predict_batch(
    request:
    BatchPredictionRequest
):

    global hybrid_classifier

    if hybrid_classifier is None:

        raise HTTPException(
            status_code=500,
            detail=
            "Model not loaded"
        )

    try:

        predictions = []

        for text in request.texts:

            result = (
                hybrid_classifier
                .predict(
                    text
                )
            )

            predictions.append({

                "text":
                text,

                "category":
                result[
                    "category"
                ],

                "confidence":
                round(
                    float(
                        result[
                            "confidence"
                        ]
                    ),
                    4
                ),

                "method":
                result.get(
                    "method",
                    "unknown"
                ),

                "alternatives":
                result.get(
                    "alternatives",
                    []
                )

            })

        return (
            BatchPredictionResponse(
                predictions=
                predictions
            )
        )

    except Exception as e:

        logger.error(
            f"Batch error: {e}"
        )

        raise HTTPException(

            status_code=500,

            detail=
            str(e)

        )

# ==================== INFO ====================

@app.get(
    "/info",
    tags=["Info"]
)

async def info():

    return {

        "model":

        "Hybrid TFIDF + Transformer",

        "primary":

        "TFIDF + LogisticRegression",

        "fallback":

        "SentenceTransformer",

        "categories": [

            "Logistics",

            "Travel",

            "Cloud/Software",

            "Utilities",

            "Office Supplies",

            "Inventory",

            "Unknown"

        ],

        "tfidf_threshold":

        0.65,

        "unknown_threshold":

        0.45

    }

# ==================== ROOT ====================

@app.get("/")

async def root():

    return {

        "name":

        "Hybrid Invoice API",

        "version":

        "2.0",

        "docs":

        "/docs",

        "health":

        "/health",

        "predict":

        "/predict",

        "batch":

        "/predict-batch"

    }

# ==================== ERROR ====================

@app.exception_handler(
    ValueError
)

async def value_error_handler(
    request,
    exc
):

    return JSONResponse(

        status_code=422,

        content={

            "detail":
            str(exc)

        }

    )

# ==================== RUN ====================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="0.0.0.0",

        port=8000,

        reload=False,

        log_level="info"

    )