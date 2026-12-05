"""Pytest fixtures for Looma backend tests."""

import os
from pathlib import Path
import sys
import tempfile

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Use isolated temp DB and storage for test runs
_TEST_TMP = Path(tempfile.mkdtemp(prefix="looma_test_"))
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{(_TEST_TMP / 'test_looma.db').as_posix()}"
os.environ["SYNC_DATABASE_URL"] = f"sqlite:///{(_TEST_TMP / 'test_looma.db').as_posix()}"
os.environ["STORAGE_DIR"] = str(_TEST_TMP / "storage")
os.environ["ALLOW_PRETRAINED_DEV_FALLBACK"] = "true"
os.environ["LOW_MEMORY_MODE"] = "true"

from app.core.config import get_settings  # noqa: E402

get_settings.cache_clear()

from app.database.session import init_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest_asyncio.fixture
async def client():
    await init_db()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac
