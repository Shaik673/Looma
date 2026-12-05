"""Security utilities: PBKDF2 password hashing, 24h session tokens, and auth dependencies."""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import UserAccount, UserSession
from app.database.session import get_db

MAX_SESSION_HOURS = 24
MAX_SESSION_SECONDS = MAX_SESSION_HOURS * 3600


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: Optional[str]) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    try:
        _, salt, expected_hex = stored_hash.split("$", 2)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_token() -> str:
    return secrets.token_urlsafe(32)


async def create_user_session(db: AsyncSession, user_id: str) -> tuple[str, datetime]:
    """Create a session strictly capped at 24 hours (1 day)."""
    raw_token = generate_token()
    expires_at = datetime.now(timezone.utc) + timedelta(hours=MAX_SESSION_HOURS)
    sess = UserSession(
        user_id=user_id,
        token_hash=hash_token(raw_token),
        expires_at=expires_at,
    )
    db.add(sess)
    await db.flush()
    return raw_token, expires_at


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


async def get_optional_session_and_user(
    authorization: Optional[str] = Header(default=None),
    db: AsyncSession = Depends(get_db),
) -> tuple[Optional[UserSession], Optional[UserAccount]]:
    raw = _extract_bearer(authorization)
    if not raw:
        return None, None
    t_hash = hash_token(raw)
    stmt = select(UserSession).where(UserSession.token_hash == t_hash)
    sess = (await db.execute(stmt)).scalar_one_or_none()
    if not sess:
        return None, None
    now = datetime.now(timezone.utc)
    exp = sess.expires_at if sess.expires_at.tzinfo else sess.expires_at.replace(tzinfo=timezone.utc)
    if exp <= now:
        await db.delete(sess)
        await db.commit()
        return None, None
    user = await db.get(UserAccount, sess.user_id)
    if not user:
        return None, None
    return sess, user


async def require_current_user(
    pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
) -> UserAccount:
    _, user = pair
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Session may have expired (24h max).",
        )
    return user
