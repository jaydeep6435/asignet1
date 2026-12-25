
import sqlite3
from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.logging import get_logger
from app.database.base import Base

logger = get_logger(__name__)

@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys_on_connect(
    dbapi_connection: Any,
    _connection_record: Any,
) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

def enable_sqlite_foreign_keys(target_engine: Engine) -> bool:
    if target_engine.dialect.name != "sqlite":
        return False
    with target_engine.connect() as conn:
        res = conn.execute(text("PRAGMA foreign_keys")).scalar()
        return bool(res)

def _build_engine_kwargs(database_url: str) -> dict[str, Any]:
    if database_url.startswith("sqlite"):
        return {"connect_args": {"check_same_thread": False}}
    return {"pool_pre_ping": True}

settings = get_settings()
engine = create_engine(
    settings.database_url,
    **_build_engine_kwargs(settings.database_url),
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_session_factory() -> sessionmaker[Session]:
    return SessionLocal

def _ensure_soft_delete_columns() -> None:
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(traffic_datasets)")).fetchall()
        }
        if cols:
            if "deleted_at" not in cols:
                conn.execute(text("ALTER TABLE traffic_datasets ADD COLUMN deleted_at DATETIME"))
            if "deletion_reason" not in cols:
                conn.execute(text("ALTER TABLE traffic_datasets ADD COLUMN deletion_reason VARCHAR(255)"))

def init_db() -> None:
    import importlib

    importlib.import_module("app.models")
    Base.metadata.create_all(bind=engine)
    _ensure_soft_delete_columns()

def check_database_connection(db: Session) -> bool:
    try:
        db.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.error("Database connectivity check failed: %s", exc)
        return False
