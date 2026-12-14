from sqlalchemy.orm import Session

from app.database import PredictionLog


def create_log(
    db: Session,
    command_text: str,
    predicted_intent: str,
    confidence: float,
) -> PredictionLog:
    """Save a prediction log entry to the database."""
    db_log = PredictionLog(
        command_text=command_text,
        predicted_intent=predicted_intent,
        confidence=confidence,
    )
    db.add(db_log)
    db.commit()
    db.refresh(db_log)
    return db_log


def get_recent_logs(
    db: Session,
    skip: int = 0,
    limit: int = 10,
) -> list[PredictionLog]:
    """Retrieve recent prediction logs ordered newest first."""
    return (
        db.query(PredictionLog)
        .order_by(PredictionLog.timestamp.desc(), PredictionLog.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
