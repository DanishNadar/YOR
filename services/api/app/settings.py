from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

repoRoot = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="YOR_", env_file=".env", extra="ignore")

    databaseUrl: str = f"sqlite:///{(repoRoot / 'data' / 'yor.db').as_posix()}"
    storageBackend: str = "local"
    storageRoot: Path = repoRoot / "data" / "storage"
    s3Endpoint: str | None = None
    s3Bucket: str = "yor"
    s3AccessKey: str | None = None
    s3SecretKey: str | None = None
    s3Region: str = "us-east-1"
    workRoot: Path = repoRoot / "data" / "jobs"
    datasetsRoot: Path = repoRoot / "data" / "datasets"
    jwtSecret: str = "change-me-in-production"
    accessTokenMinutes: int = 30
    refreshTokenDays: int = 30
    signedUrlSeconds: int = 900
    taskBackend: str = "inline"
    redisUrl: str = "redis://localhost:6379/0"
    maxUploadBytes: int = 20 * 1024**3
    uploadChunkBytes: int = 8 * 1024**2
    maxConcurrentJobsPerUser: int = 2
    rateLimitPerMinute: int = 600
    corsOrigins: str = "http://localhost:3000,http://localhost:8081"
    publicBaseUrl: str = "http://localhost:8000"
    allowRegistration: bool = True


@lru_cache
def getSettings() -> Settings:
    return Settings()
