import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.crud import create_log, get_recent_logs
from app.database import get_db, init_db
from app.model import Classifier
from app.schemas import (
    ErrorResponse,
    HealthCheck,
    LogResponse,
    PredictRequest,
    PredictResponse,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

classifier: Classifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    logger.info("Starting up...")
    init_db()
    try:
        classifier = Classifier()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        classifier = None
    logger.info("Application ready")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="In-Vehicle Intent Classifier",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    return {"message": "In-Vehicle Classifier is running!"}


@app.get("/health", response_model=HealthCheck)
def health_check(db: Session = Depends(get_db)):
    health = {"status": "healthy", "checks": {}}

    try:
        db.execute(text("SELECT 1"))
        health["checks"]["database"] = "ok"
    except Exception:
        health["checks"]["database"] = "unhealthy"
        health["status"] = "degraded"

    if classifier is None or not classifier.is_ready():
        health["checks"]["model"] = "unhealthy"
        health["status"] = "degraded"
    else:
        health["checks"]["model"] = "ok"

    return health


@app.get(
    "/ready",
    responses={503: {"model": ErrorResponse}},
)
def readiness(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        if classifier is None or not classifier.is_ready():
            raise HTTPException(status_code=503, detail="Model not ready")
        return {"status": "ready"}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="Not ready")


@app.get("/live")
def liveness():
    return {"status": "alive"}


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def predict(request: PredictRequest, db: Session = Depends(get_db)):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        intent, confidence = classifier.predict(request.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction service unavailable")

    try:
        create_log(db, request.text, intent, confidence)
    except SQLAlchemyError as e:
        logger.error(f"Failed to persist prediction log: {e}", exc_info=True)

    logger.info(f"Predicted intent={intent} confidence={confidence:.2f}")
    return PredictResponse(intent=intent, confidence=confidence)


@app.get("/logs", response_model=list[LogResponse])
def read_logs(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    return get_recent_logs(db, skip=skip, limit=limit)
