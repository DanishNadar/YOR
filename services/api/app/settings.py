from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

repoRoot = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="YOR_", env_file=".env", extra="ignore", populate_by_name=True)

    # Falls back to the variables the Vercel Neon integration injects
    databaseUrl: str = Field(f"sqlite:///{(repoRoot / 'data' / 'yor.db').as_posix()}", validation_alias=AliasChoices("YOR_DATABASEURL", "DATABASE_URL"))
    storageBackend: str = "local"
    storageRoot: Path = repoRoot / "data" / "storage"
    s3Endpoint: str | None = Field(None, validation_alias=AliasChoices("YOR_S3ENDPOINT", "AWS_ENDPOINT_URL_S3"))
    s3Bucket: str = "yor"
    s3AccessKey: str | None = Field(None, validation_alias=AliasChoices("YOR_S3ACCESSKEY", "AWS_ACCESS_KEY_ID"))
    s3SecretKey: str | None = Field(None, validation_alias=AliasChoices("YOR_S3SECRETKEY", "AWS_SECRET_ACCESS_KEY"))
    s3Region: str = Field("us-east-1", validation_alias=AliasChoices("YOR_S3REGION", "AWS_REGION"))
    # Vercel Sandbox job runner (taskBackend "sandbox"): snapshot built by scripts/build_worker_snapshot.py
    sandboxSnapshotId: str | None = None
    sandboxHome: str = "/vercel"
    sandboxVcpus: int = 4
    sandboxMinutes: int = 45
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

    # Neon and Heroku-style URLs name no driver; SQLAlchemy needs psycopg 3 spelled out
    @field_validator("databaseUrl")
    @classmethod
    def useDriver(cls, value: str) -> str:
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix):]
        return value


@lru_cache
def getSettings() -> Settings:
    return Settings()
