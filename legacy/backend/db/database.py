import os
from sqlmodel import SQLModel, create_engine, Session
from backend.core.paths import get_db_path

engine = None

def init_db():
    global engine
    db_path = get_db_path()
    # SQLModel uses sqlite:/// format
    sqlite_url = f"sqlite:///{db_path}"
    engine = create_engine(sqlite_url, echo=False)
    
    # Import models so they are registered with SQLModel
    from backend.db.models import Job, MetricSnapshot, DiagnosticEvent, DatasetMeta, CalibrationFeedback, WorkerHeartbeat
    
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session
