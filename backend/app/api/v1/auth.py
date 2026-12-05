"""Authentication, 24h sessions, email verification/reset tokens, profile, and OAuth endpoints."""

from datetime import datetime, timedelta, timezone
import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import (
    MAX_SESSION_SECONDS,
    create_user_session,
    generate_token,
    get_optional_session_and_user,
    hash_password,
    hash_token,
    require_current_user,
    verify_password,
)
from app.database.models import (
    ActivityEvent,
    AuthToken,
    ResearchPaper,
    ScientificEntity,
    ScientificRelation,
    UserAccount,
    UserSession,
)
from app.database.session import get_db

router = APIRouter(prefix="/auth", tags=["Authentication"])


class SignupRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    organization: Optional[str] = Field(default=None, max_length=255)
    role_title: Optional[str] = Field(default=None, max_length=255)
    bio: Optional[str] = Field(default=None, max_length=1000)
    avatar_url: Optional[str] = Field(default=None, max_length=1024)


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=8, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str = Field(..., min_length=8, max_length=128)


class VerifyEmailRequest(BaseModel):
    token: str


class OAuthCallbackRequest(BaseModel):
    code: str
    redirect_uri: str


def _serialize_user(user: UserAccount, expires_at: Optional[datetime] = None) -> Dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "avatar_url": user.avatar_url,
        "bio": user.bio,
        "organization": user.organization,
        "role_title": user.role_title,
        "is_verified": bool(user.is_verified),
        "auth_providers": list(user.auth_providers or ["credentials"]),
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "session_expires_at": expires_at.isoformat() if expires_at else None,
        "max_session_seconds": MAX_SESSION_SECONDS,
    }


@router.post("/signup", status_code=201)
async def signup(payload: SignupRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    existing = (
        await db.execute(select(UserAccount).where(UserAccount.email == email_norm))
    ).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    user = UserAccount(
        email=email_norm,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        is_verified=0,
        auth_providers=["credentials"],
    )
    db.add(user)
    await db.flush()

    verify_raw = generate_token()
    db.add(
        AuthToken(
            user_id=user.id,
            purpose="verify_email",
            token_hash=hash_token(verify_raw),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
        )
    )
    session_token, expires_at = await create_user_session(db, user.id)
    db.add(
        ActivityEvent(
            user_id=user.id,
            event_type="signup",
            title=f"Account created for {user.full_name}",
            detail=f"Registered with {email_norm} (24h session issued)",
        )
    )
    await db.commit()

    return {
        "access_token": session_token,
        "token_type": "bearer",
        "expires_at": expires_at.isoformat(),
        "verification_token": verify_raw,
        "user": _serialize_user(user, expires_at),
    }


@router.post("/login")
async def login(payload: LoginRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    user = (
        await db.execute(select(UserAccount).where(UserAccount.email == email_norm))
    ).scalar_one_or_none()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    session_token, expires_at = await create_user_session(db, user.id)
    db.add(
        ActivityEvent(
            user_id=user.id,
            event_type="login",
            title=f"{user.full_name} signed in",
            detail="Authenticated via email/password (max 24h session)",
        )
    )
    await db.commit()

    return {
        "access_token": session_token,
        "token_type": "bearer",
        "expires_at": expires_at.isoformat(),
        "user": _serialize_user(user, expires_at),
    }


@router.post("/logout")
async def logout(
    pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    sess, _ = pair
    if sess:
        await db.delete(sess)
        await db.commit()
    return {"logged_out": True}


@router.get("/me")
async def get_me(
    pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    sess, user = pair
    if not user or not sess:
        raise HTTPException(status_code=401, detail="Not authenticated or session expired.")

    user_paper_ids = (
        await db.execute(select(ResearchPaper.id).where(ResearchPaper.user_id == user.id))
    ).scalars().all()
    paper_count = len(user_paper_ids)
    if user_paper_ids:
        entity_count = (
            await db.execute(
                select(func.count(ScientificEntity.id)).where(ScientificEntity.paper_id.in_(user_paper_ids))
            )
        ).scalar_one() or 0
        relation_count = (
            await db.execute(
                select(func.count(ScientificRelation.id)).where(ScientificRelation.paper_id.in_(user_paper_ids))
            )
        ).scalar_one() or 0
    else:
        entity_count = 0
        relation_count = 0

    data = _serialize_user(user, sess.expires_at)
    data["stats"] = {
        "papers_analyzed": paper_count,
        "entities_extracted": entity_count,
        "relations_mapped": relation_count,
    }
    return data


@router.patch("/profile")
async def update_profile(
    payload: ProfileUpdateRequest,
    user: UserAccount = Depends(require_current_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()
    if payload.organization is not None:
        user.organization = payload.organization.strip() or None
    if payload.role_title is not None:
        user.role_title = payload.role_title.strip() or None
    if payload.bio is not None:
        user.bio = payload.bio.strip() or None
    if payload.avatar_url is not None:
        user.avatar_url = payload.avatar_url.strip() or None

    db.add(
        ActivityEvent(
            user_id=user.id,
            event_type="profile_update",
            title="Profile updated",
            detail=f"Updated profile details for {user.full_name}",
        )
    )
    await db.commit()
    await db.refresh(user)
    return _serialize_user(user)


@router.post("/change-password")
async def change_password(
    payload: ChangePasswordRequest,
    user: UserAccount = Depends(require_current_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    if user.password_hash and not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    user.password_hash = hash_password(payload.new_password)
    await db.commit()
    return {"updated": True}


@router.post("/verify-email")
async def verify_email(payload: VerifyEmailRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    t_hash = hash_token(payload.token)
    tok = (
        await db.execute(
            select(AuthToken).where(
                AuthToken.token_hash == t_hash,
                AuthToken.purpose == "verify_email",
                AuthToken.used_at.is_(None),
            )
        )
    ).scalar_one_or_none()
    if not tok:
        raise HTTPException(status_code=400, detail="Invalid or already used verification token.")
    now = datetime.now(timezone.utc)
    exp = tok.expires_at if tok.expires_at.tzinfo else tok.expires_at.replace(tzinfo=timezone.utc)
    if exp <= now:
        raise HTTPException(status_code=400, detail="Verification token has expired.")

    user = await db.get(UserAccount, tok.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    user.is_verified = 1
    tok.used_at = now
    await db.commit()
    return {"verified": True, "email": user.email}


@router.post("/resend-verification")
async def resend_verification(
    user: UserAccount = Depends(require_current_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    raw_tok = generate_token()
    db.add(
        AuthToken(
            user_id=user.id,
            purpose="verify_email",
            token_hash=hash_token(raw_tok),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
        )
    )
    await db.commit()
    return {"email": user.email, "full_name": user.full_name, "verification_token": raw_tok}


@router.post("/forgot-password")
async def forgot_password(payload: ForgotPasswordRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    user = (
        await db.execute(select(UserAccount).where(UserAccount.email == email_norm))
    ).scalar_one_or_none()
    if not user:
        return {"requested": True, "reset_token": None}

    raw_tok = generate_token()
    db.add(
        AuthToken(
            user_id=user.id,
            purpose="reset_password",
            token_hash=hash_token(raw_tok),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    )
    await db.commit()
    return {
        "requested": True,
        "email": user.email,
        "full_name": user.full_name,
        "reset_token": raw_tok,
    }


@router.post("/reset-password")
async def reset_password(payload: ResetPasswordRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    t_hash = hash_token(payload.token)
    tok = (
        await db.execute(
            select(AuthToken).where(
                AuthToken.token_hash == t_hash,
                AuthToken.purpose == "reset_password",
                AuthToken.used_at.is_(None),
            )
        )
    ).scalar_one_or_none()
    if not tok:
        raise HTTPException(status_code=400, detail="Invalid or already used reset token.")
    now = datetime.now(timezone.utc)
    exp = tok.expires_at if tok.expires_at.tzinfo else tok.expires_at.replace(tzinfo=timezone.utc)
    if exp <= now:
        raise HTTPException(status_code=400, detail="Reset token has expired.")

    user = await db.get(UserAccount, tok.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    user.password_hash = hash_password(payload.new_password)
    tok.used_at = now
    await db.commit()
    return {"reset": True}


def _oauth_provider_cfg(provider: str) -> Dict[str, str]:
    p = provider.lower()
    if p == "google":
        return {
            "client_id": os.getenv("GOOGLE_CLIENT_ID", ""),
            "client_secret": os.getenv("GOOGLE_CLIENT_SECRET", ""),
            "auth_url": "https://accounts.google.com/o/oauth2/v2/auth",
            "token_url": "https://oauth2.googleapis.com/token",
            "scope": "openid email profile",
        }
    if p == "github":
        return {
            "client_id": os.getenv("GITHUB_CLIENT_ID", ""),
            "client_secret": os.getenv("GITHUB_CLIENT_SECRET", ""),
            "auth_url": "https://github.com/login/oauth/authorize",
            "token_url": "https://github.com/login/oauth/access_token",
            "scope": "read:user user:email",
        }
    if p == "linkedin":
        return {
            "client_id": os.getenv("LINKEDIN_CLIENT_ID", ""),
            "client_secret": os.getenv("LINKEDIN_CLIENT_SECRET", ""),
            "auth_url": "https://www.linkedin.com/oauth/v2/authorization",
            "token_url": "https://www.linkedin.com/oauth/v2/accessToken",
            "scope": "openid profile email",
        }
    raise HTTPException(status_code=404, detail=f"Unsupported OAuth provider: {provider}")


@router.get("/oauth/{provider}/url")
async def get_oauth_url(provider: str, redirect_uri: str = Query(...)) -> Dict[str, Any]:
    cfg = _oauth_provider_cfg(provider)
    if not cfg["client_id"]:
        return {
            "configured": False,
            "provider": provider.lower(),
            "detail": f"{provider.capitalize()} OAuth is not configured yet. Set {provider.upper()}_CLIENT_ID and {provider.upper()}_CLIENT_SECRET in .env.",
        }
    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": cfg["scope"],
        "state": provider.lower(),
    }
    return {
        "configured": True,
        "provider": provider.lower(),
        "url": f"{cfg['auth_url']}?{urlencode(params)}",
    }


@router.post("/oauth/{provider}/callback")
async def oauth_callback(
    provider: str,
    payload: OAuthCallbackRequest,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    cfg = _oauth_provider_cfg(provider)
    if not cfg["client_id"] or not cfg["client_secret"]:
        raise HTTPException(
            status_code=400,
            detail=f"{provider.capitalize()} OAuth credentials are not configured on the server.",
        )

    p = provider.lower()
    async with httpx.AsyncClient(timeout=15.0) as client:
        token_res = await client.post(
            cfg["token_url"],
            data={
                "client_id": cfg["client_id"],
                "client_secret": cfg["client_secret"],
                "code": payload.code,
                "redirect_uri": payload.redirect_uri,
                "grant_type": "authorization_code",
            },
            headers={"Accept": "application/json"},
        )
        if token_res.status_code >= 400:
            raise HTTPException(status_code=400, detail="Failed to exchange OAuth authorization code.")
        access_token = token_res.json().get("access_token")
        if not access_token:
            raise HTTPException(status_code=400, detail="OAuth access token missing from provider response.")

        headers = {"Authorization": f"Bearer {access_token}"}
        email = ""
        name = ""
        avatar = None

        if p == "google":
            u_res = await client.get("https://www.googleapis.com/oauth2/v3/userinfo", headers=headers)
            u_data = u_res.json()
            email = (u_data.get("email") or "").lower()
            name = u_data.get("name") or email.split("@")[0]
            avatar = u_data.get("picture")
        elif p == "github":
            u_res = await client.get("https://api.github.com/user", headers=headers)
            u_data = u_res.json()
            name = u_data.get("name") or u_data.get("login") or "GitHub Researcher"
            avatar = u_data.get("avatar_url")
            email = (u_data.get("email") or "").lower()
            if not email:
                em_res = await client.get("https://api.github.com/user/emails", headers=headers)
                for em in em_res.json():
                    if em.get("primary") and em.get("email"):
                        email = em["email"].lower()
                        break
        elif p == "linkedin":
            u_res = await client.get("https://api.linkedin.com/v2/userinfo", headers=headers)
            u_data = u_res.json()
            email = (u_data.get("email") or "").lower()
            name = u_data.get("name") or "LinkedIn Researcher"
            avatar = u_data.get("picture")

    if not email:
        raise HTTPException(status_code=400, detail="Provider did not return an email address.")

    user = (
        await db.execute(select(UserAccount).where(UserAccount.email == email))
    ).scalar_one_or_none()
    if not user:
        user = UserAccount(
            email=email,
            full_name=name,
            avatar_url=avatar,
            is_verified=1,
            auth_providers=[p],
        )
        db.add(user)
        await db.flush()
    else:
        provs = list(user.auth_providers or [])
        if p not in provs:
            provs.append(p)
            user.auth_providers = provs
        if avatar and not user.avatar_url:
            user.avatar_url = avatar
        user.is_verified = 1

    session_token, expires_at = await create_user_session(db, user.id)
    db.add(
        ActivityEvent(
            user_id=user.id,
            event_type="login",
            title=f"{user.full_name} signed in via {provider.capitalize()}",
            detail=f"OAuth authentication ({p})",
        )
    )
    await db.commit()

    return {
        "access_token": session_token,
        "token_type": "bearer",
        "expires_at": expires_at.isoformat(),
        "user": _serialize_user(user, expires_at),
    }
