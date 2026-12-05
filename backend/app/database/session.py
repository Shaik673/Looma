"""Database engine and async/sync session management."""

from typing import AsyncGenerator

from sqlalchemy import create_engine, event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.database.base import Base

settings = get_settings()

is_sqlite = settings.DATABASE_URL.startswith("sqlite")

async_engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False} if is_sqlite else {},
)

if is_sqlite:
    @event.listens_for(async_engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)

sync_is_sqlite = settings.SYNC_DATABASE_URL.startswith("sqlite")
sync_engine = create_engine(
    settings.SYNC_DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False} if sync_is_sqlite else {},
)
SyncSessionLocal = sessionmaker(bind=sync_engine, autoflush=False, autocommit=False)


async def init_db() -> None:
    """Create tables if they do not exist (Alembic is used for production migrations)."""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if is_sqlite:
            # Ensure research_papers.user_id exists on existing local SQLite databases
            res = await conn.exec_driver_sql("PRAGMA table_info(research_papers)")
            cols = {row[1] for row in res.fetchall()}
            if "user_id" not in cols:
                await conn.exec_driver_sql("ALTER TABLE research_papers ADD COLUMN user_id VARCHAR(36)")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()
