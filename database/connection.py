"""SQLAlchemy engine and session management for PostgreSQL."""

from __future__ import annotations

from typing import Generator, Optional, Tuple

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import Settings, get_settings
from database.models import Base

_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker] = None


def create_db_engine(database_url: Optional[str] = None, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine with pool pre-ping enabled."""
    url = database_url or get_settings().database_url
    kwargs: dict = {"echo": echo, "future": True}
    if not url.startswith("sqlite"):
        kwargs["pool_pre_ping"] = True
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 10
    return create_engine(url, **kwargs)


def get_engine(settings: Optional[Settings] = None) -> Engine:
    global _engine
    if _engine is None:
        cfg = settings or get_settings()
        _engine = create_db_engine(database_url=cfg.database_url, echo=cfg.db_echo)
    return _engine


def get_session_factory(settings: Optional[Settings] = None) -> sessionmaker:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(settings), autoflush=False, autocommit=False, expire_on_commit=False
        )
    return _session_factory


def init_db(engine: Optional[Engine] = None) -> None:
    """Create all TradeSense AI database tables if they do not exist."""
    target = engine or get_engine()
    Base.metadata.create_all(bind=target)


def check_db_connection(engine: Optional[Engine] = None) -> Tuple[bool, Optional[str]]:
    """Return ``(is_connected, error_message)`` without raising."""
    try:
        target = engine or get_engine()
        with target.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
