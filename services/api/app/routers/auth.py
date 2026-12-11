from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import getDb
from app.models import AuthSession, User
from app.schemas import ConsentUpdate, LoginRequest, RefreshRequest, RegisterRequest, TokenResponse, UserOut
from app.security import createSession, currentUser, hashPassword, hashToken, issueAccessToken, verifyPassword
from app.settings import getSettings
from app.storage import getStorage

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(body: RegisterRequest, request: Request, db: Session = Depends(getDb)) -> TokenResponse:
    if not getSettings().allowRegistration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "registration is disabled on this server")
    if db.scalar(select(User).where(User.email == body.email.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT, "email already registered")
    user = User(email=body.email.lower(), passwordHash=hashPassword(body.password), displayName=body.displayName)
    db.add(user)
    db.commit()
    access, refresh = createSession(db, user, request.headers.get("user-agent"))
    return TokenResponse(accessToken=access, refreshToken=refresh)


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, request: Request, db: Session = Depends(getDb)) -> TokenResponse:
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None or not verifyPassword(body.password, user.passwordHash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid email or password")
    access, refresh = createSession(db, user, request.headers.get("user-agent"))
    return TokenResponse(accessToken=access, refreshToken=refresh)


# Refresh tokens rotate: each use revokes the old session and issues a new pair
@router.post("/refresh", response_model=TokenResponse)
def refresh(body: RefreshRequest, request: Request, db: Session = Depends(getDb)) -> TokenResponse:
    session = db.scalar(select(AuthSession).where(AuthSession.refreshTokenHash == hashToken(body.refreshToken)))
    expires = session.expiresAt.replace(tzinfo=timezone.utc) if session and session.expiresAt.tzinfo is None else (session.expiresAt if session else None)
    if session is None or session.revoked or expires < datetime.now(timezone.utc):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "refresh token invalid or expired")
    session.revoked = True
    user = db.get(User, session.userId)
    access, newRefresh = createSession(db, user, request.headers.get("user-agent"))
    return TokenResponse(accessToken=access, refreshToken=newRefresh)


@router.post("/logout", status_code=204)
def logout(body: RefreshRequest, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> None:
    session = db.scalar(select(AuthSession).where(AuthSession.refreshTokenHash == hashToken(body.refreshToken), AuthSession.userId == user.id))
    if session:
        session.revoked = True
        db.commit()


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(currentUser)) -> User:
    return user


@router.patch("/me/consent", response_model=UserOut)
def updateConsent(body: ConsentUpdate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> User:
    user.trainingConsent = body.trainingConsent
    db.commit()
    return user


# Account deletion removes every project, observation and artifact from storage and the database
@router.delete("/me", status_code=204)
def deleteAccount(db: Session = Depends(getDb), user: User = Depends(currentUser)) -> None:
    getStorage().delete(f"users/{user.id}")
    import shutil

    from app.models import ReconstructionJob

    for job in db.scalars(select(ReconstructionJob).where(ReconstructionJob.ownerId == user.id)):
        shutil.rmtree(getSettings().workRoot / job.id, ignore_errors=True)
    db.delete(user)
    db.commit()
