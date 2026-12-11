from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.db import getDb
from app.models import AuthSession, Project, ReconstructionJob, User
from app.settings import getSettings

bearer = HTTPBearer(auto_error=False)


def hashPassword(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verifyPassword(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


def hashToken(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issueAccessToken(userId: str, sessionId: str) -> str:
    settings = getSettings()
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": userId, "sid": sessionId, "iat": now, "exp": now + timedelta(minutes=settings.accessTokenMinutes), "typ": "access"}, settings.jwtSecret, algorithm="HS256")


def createSession(db: Session, user: User, userAgent: str | None) -> tuple[str, str]:
    refreshToken = secrets.token_urlsafe(48)
    session = AuthSession(userId=user.id, refreshTokenHash=hashToken(refreshToken), userAgent=(userAgent or "")[:400], expiresAt=datetime.now(timezone.utc) + timedelta(days=getSettings().refreshTokenDays))
    db.add(session)
    db.commit()
    return issueAccessToken(user.id, session.id), refreshToken


def currentUser(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(getDb)) -> User:
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(credentials.credentials, getSettings().jwtSecret, algorithms=["HS256"])
    except jwt.PyJWTError as error:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"invalid token: {error}") from error
    session = db.get(AuthSession, payload.get("sid"))
    if session is None or session.revoked:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "session revoked")
    user = db.get(User, payload["sub"])
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user no longer exists")
    return user


# Ownership checks return 404 rather than 403 so resource existence is not leaked
def ownedProject(projectId: str, user: User, db: Session) -> Project:
    project = db.get(Project, projectId)
    if project is None or project.ownerId != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "project not found")
    return project


def ownedJob(jobId: str, user: User, db: Session) -> ReconstructionJob:
    job = db.get(ReconstructionJob, jobId)
    if job is None or job.ownerId != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return job


# HMAC-signed, expiring URLs for the local storage backend (S3 uses native presigned URLs)
def signPath(key: str, expiresAt: int) -> str:
    return hmac.new(getSettings().jwtSecret.encode(), f"{key}:{expiresAt}".encode(), hashlib.sha256).hexdigest()


def verifySignature(key: str, expiresAt: int, signature: str) -> bool:
    return expiresAt >= int(time.time()) and hmac.compare_digest(signPath(key, expiresAt), signature)


# Sliding-window limiter per client; process-local, so deploy behind a shared limiter when scaling out
class RateLimiter:
    def __init__(self, perMinute: int):
        self.perMinute = perMinute
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        window = self.hits[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.perMinute:
            return False
        window.append(now)
        return True


rateLimiter = RateLimiter(getSettings().rateLimitPerMinute)


def clientKey(request: Request) -> str:
    authorization = request.headers.get("authorization", "")
    return hashToken(authorization)[:16] if authorization else (request.client.host if request.client else "unknown")
