from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.routers import auth, jobs, projects, system, uploads
from app.security import clientKey, rateLimiter
from app.settings import getSettings


@asynccontextmanager
async def lifespan(_: FastAPI):
    from app.db import Base, engine
    from app.jobs import requeueStaleJobs

    # Refuse to serve a shared deployment with the development signing key
    if engine.url.get_backend_name() != "sqlite" and getSettings().jwtSecret == "change-me-in-production":
        raise RuntimeError("set YOR_JWTSECRET to a random value of at least 32 bytes before running against Postgres")
    # SQLite dev databases are created on demand; Postgres deployments run `alembic upgrade head`
    if engine.url.get_backend_name() == "sqlite":
        Base.metadata.create_all(engine)
    if getSettings().taskBackend == "inline":
        requeueStaleJobs()
    yield


app = FastAPI(
    title="YOR API",
    version="0.1.0",
    description="Your Only Reconstruction: projects, captures, resumable uploads, reconstruction jobs, artifacts and research experiments.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in getSettings().corsOrigins.split(",") if o.strip()], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def rateLimit(request: Request, callNext):
    if request.url.path not in ("/health",) and not rateLimiter.check(clientKey(request)):
        return JSONResponse({"detail": "rate limit exceeded"}, status_code=429, headers={"Retry-After": "60"})
    response = await callNext(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


for module in (auth, projects, uploads, jobs, system):
    app.include_router(module.router)
