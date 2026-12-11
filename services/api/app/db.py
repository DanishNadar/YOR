from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.settings import getSettings


class Base(DeclarativeBase):
    pass


def buildEngine(url: str):
    isSqlite = url.startswith("sqlite")
    engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30} if isSqlite else {}, pool_pre_ping=True)
    if isSqlite:
        @event.listens_for(engine, "connect")
        def enableForeignKeys(connection, _):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()
    return engine


engine = buildEngine(getSettings().databaseUrl)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def getDb() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
