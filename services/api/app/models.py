from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def newId() -> str:
    return uuid.uuid4().hex


def utcNow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    passwordHash: Mapped[str] = mapped_column(String(200))
    displayName: Mapped[str | None] = mapped_column(String(200))
    trainingConsent: Mapped[bool] = mapped_column(Boolean, default=False)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    projects: Mapped[list[Project]] = relationship(back_populates="owner", cascade="all, delete-orphan")


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    userId: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    refreshTokenHash: Mapped[str] = mapped_column(String(128), unique=True)
    userAgent: Mapped[str | None] = mapped_column(String(400))
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    expiresAt: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    ownerId: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    subjectType: Mapped[str] = mapped_column(String(40), default="object")
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    updatedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow, onupdate=utcNow)
    owner: Mapped[User] = relationship(back_populates="projects")
    captureSessions: Mapped[list[CaptureSession]] = relationship(back_populates="project", cascade="all, delete-orphan")
    jobs: Mapped[list[ReconstructionJob]] = relationship(back_populates="project", cascade="all, delete-orphan")
    versions: Mapped[list[ProjectVersion]] = relationship(back_populates="project", cascade="all, delete-orphan", order_by="ProjectVersion.number")


class CaptureSession(Base):
    __tablename__ = "capture_sessions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    projectId: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20), default="images")
    device: Mapped[dict | None] = mapped_column(JSON)
    notes: Mapped[str | None] = mapped_column(Text)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    project: Mapped[Project] = relationship(back_populates="captureSessions")
    observations: Mapped[list[Observation]] = relationship(back_populates="captureSession", cascade="all, delete-orphan")


class Observation(Base):
    __tablename__ = "observations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    captureSessionId: Mapped[str] = mapped_column(ForeignKey("capture_sessions.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    filename: Mapped[str] = mapped_column(String(300))
    storageKey: Mapped[str] = mapped_column(String(500))
    contentType: Mapped[str] = mapped_column(String(100))
    sizeBytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    durationMs: Mapped[float | None] = mapped_column(Float)
    capturedAt: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sensorMetadata: Mapped[dict | None] = mapped_column(JSON)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    captureSession: Mapped[CaptureSession] = relationship(back_populates="observations")


class Upload(Base):
    __tablename__ = "uploads"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    ownerId: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    captureSessionId: Mapped[str] = mapped_column(ForeignKey("capture_sessions.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(300))
    contentType: Mapped[str] = mapped_column(String(100))
    totalBytes: Mapped[int] = mapped_column(BigInteger)
    chunkBytes: Mapped[int] = mapped_column(Integer)
    receivedParts: Mapped[list] = mapped_column(JSON, default=list)
    backendState: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="open")
    sensorMetadata: Mapped[dict | None] = mapped_column(JSON)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)


class ReconstructionJob(Base):
    __tablename__ = "reconstruction_jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    projectId: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    ownerId: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    mode: Mapped[str] = mapped_column(String(30))
    profile: Mapped[str] = mapped_column(String(30))
    objective: Mapped[str] = mapped_column(String(30))
    config: Mapped[dict] = mapped_column(JSON)
    inputObservationIds: Mapped[list] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    currentStage: Mapped[str | None] = mapped_column(String(60))
    progress: Mapped[float | None] = mapped_column(Float)
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    cancelRequested: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str | None] = mapped_column(Text)
    actionableError: Mapped[str | None] = mapped_column(Text)
    workerId: Mapped[str | None] = mapped_column(String(100))
    heartbeatAt: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    idempotencyKey: Mapped[str | None] = mapped_column(String(100))
    parentVersionId: Mapped[str | None] = mapped_column(String(32))
    summary: Mapped[dict | None] = mapped_column(JSON)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    startedAt: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finishedAt: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    project: Mapped[Project] = relationship(back_populates="jobs")
    stages: Mapped[list[JobStage]] = relationship(back_populates="job", cascade="all, delete-orphan")
    artifacts: Mapped[list[Artifact]] = relationship(back_populates="job", cascade="all, delete-orphan")
    __table_args__ = (UniqueConstraint("ownerId", "idempotencyKey", name="uq_job_idempotency"),)


class JobStage(Base):
    __tablename__ = "job_stages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    jobId: Mapped[str] = mapped_column(ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(60))
    status: Mapped[str] = mapped_column(String(20))
    progress: Mapped[float | None] = mapped_column(Float)
    message: Mapped[str | None] = mapped_column(Text)
    runtimeSeconds: Mapped[float | None] = mapped_column(Float)
    peakRssBytes: Mapped[int | None] = mapped_column(BigInteger)
    updatedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow, onupdate=utcNow)
    job: Mapped[ReconstructionJob] = relationship(back_populates="stages")
    __table_args__ = (UniqueConstraint("jobId", "name", name="uq_stage"),)


class JobEvent(Base):
    __tablename__ = "job_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    jobId: Mapped[str] = mapped_column(ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), index=True)
    type: Mapped[str] = mapped_column(String(20))
    payload: Mapped[dict] = mapped_column(JSON)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)


class Artifact(Base):
    __tablename__ = "artifacts"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    jobId: Mapped[str] = mapped_column(ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(40))
    stage: Mapped[str] = mapped_column(String(60))
    relativePath: Mapped[str] = mapped_column(String(500))
    storageKey: Mapped[str] = mapped_column(String(500))
    sizeBytes: Mapped[int] = mapped_column(BigInteger)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    job: Mapped[ReconstructionJob] = relationship(back_populates="artifacts")


class ProjectVersion(Base):
    __tablename__ = "project_versions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    projectId: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    jobId: Mapped[str] = mapped_column(ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"))
    parentId: Mapped[str | None] = mapped_column(String(32))
    observationCount: Mapped[int] = mapped_column(Integer)
    note: Mapped[str | None] = mapped_column(Text)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
    project: Mapped[Project] = relationship(back_populates="versions")
    __table_args__ = (UniqueConstraint("projectId", "number", name="uq_version_number"),)


class Metric(Base):
    __tablename__ = "metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    jobId: Mapped[str] = mapped_column(ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    value: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(30))
    isProxy: Mapped[bool] = mapped_column(Boolean, default=False)
    details: Mapped[dict | None] = mapped_column(JSON)


class ExportRecord(Base):
    __tablename__ = "exports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    jobId: Mapped[str] = mapped_column(ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), index=True)
    format: Mapped[str] = mapped_column(String(20))
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    artifactId: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(20), default="ready")
    report: Mapped[dict | None] = mapped_column(JSON)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)


class ModelRecord(Base):
    __tablename__ = "models"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    task: Mapped[str] = mapped_column(String(40))
    license: Mapped[str] = mapped_column(String(200))
    revision: Mapped[str | None] = mapped_column(String(80))
    available: Mapped[bool] = mapped_column(Boolean)
    blockedReasons: Mapped[list] = mapped_column(JSON, default=list)
    checkedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=newId)
    ownerId: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    results: Mapped[dict | None] = mapped_column(JSON)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcNow)
