from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

ModeName = Literal["auto", "single-view", "scene", "multi-image", "video", "face", "dynamic", "progressive"]
ProfileName = Literal["fast", "balanced", "high-fidelity", "research"]
ObjectiveName = Literal["fabrication", "visual", "spatial", "dynamic", "research"]


class OrmModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=200)
    displayName: str | None = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class RefreshRequest(BaseModel):
    refreshToken: str


class TokenResponse(BaseModel):
    accessToken: str
    refreshToken: str
    tokenType: str = "bearer"


class UserOut(OrmModel):
    id: str
    email: str
    displayName: str | None
    trainingConsent: bool
    createdAt: datetime


class ConsentUpdate(BaseModel):
    trainingConsent: bool


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    subjectType: Literal["object", "face", "person", "scene", "dynamic"] = "object"


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    description: str | None = None


class ProjectOut(OrmModel):
    id: str
    name: str
    description: str | None
    subjectType: str
    createdAt: datetime
    updatedAt: datetime


class CaptureSessionCreate(BaseModel):
    kind: Literal["images", "video", "mixed"] = "images"
    device: dict[str, Any] | None = None
    notes: str | None = None


class CaptureSessionOut(OrmModel):
    id: str
    projectId: str
    kind: str
    device: dict[str, Any] | None
    createdAt: datetime


class ObservationOut(OrmModel):
    id: str
    captureSessionId: str
    kind: str
    filename: str
    contentType: str
    sizeBytes: int
    sha256: str
    width: int | None
    height: int | None
    durationMs: float | None
    sensorMetadata: dict[str, Any] | None
    createdAt: datetime


class UploadCreate(BaseModel):
    captureSessionId: str
    filename: str = Field(max_length=300)
    contentType: str
    totalBytes: int = Field(gt=0)
    sensorMetadata: dict[str, Any] | None = None


class UploadOut(OrmModel):
    id: str
    filename: str
    totalBytes: int
    chunkBytes: int
    receivedParts: list[int]
    status: str
    # True when parts go straight to object storage (POST .../parts/{n}/url, PUT there, then .../confirm)
    directUpload: bool = False


class ReconstructionCreate(BaseModel):
    mode: ModeName = "auto"
    profile: ProfileName = "balanced"
    objective: ObjectiveName = "visual"
    observationIds: list[str] | None = None
    captureSessionIds: list[str] | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    idempotencyKey: str | None = Field(default=None, max_length=100)


class RefineRequest(BaseModel):
    captureSessionIds: list[str] | None = None
    profile: ProfileName = "balanced"
    objective: ObjectiveName = "visual"


class StageOut(OrmModel):
    name: str
    status: str
    progress: float | None
    message: str | None
    runtimeSeconds: float | None
    peakRssBytes: int | None


class JobOut(OrmModel):
    id: str
    projectId: str
    mode: str
    profile: str
    objective: str
    status: str
    currentStage: str | None
    progress: float | None
    attempt: int
    error: str | None
    actionableError: str | None
    createdAt: datetime
    startedAt: datetime | None
    finishedAt: datetime | None
    config: dict[str, Any]
    summary: dict[str, Any] | None
    stages: list[StageOut] = []


class ArtifactOut(OrmModel):
    id: str
    kind: str
    stage: str
    relativePath: str
    sizeBytes: int
    meta: dict[str, Any]
    url: str | None = None


class MetricOut(OrmModel):
    name: str
    value: float | None
    unit: str | None
    isProxy: bool
    details: dict[str, Any] | None


class VersionOut(OrmModel):
    id: str
    number: int
    jobId: str
    parentId: str | None
    observationCount: int
    note: str | None
    createdAt: datetime


class ExportRequest(BaseModel):
    variant: str | None = None
    format: Literal["stl", "obj", "glb", "gltf", "ply", "3mf"] = "stl"
    scaleToMm: float | None = Field(default=None, gt=0, description="apply a known physical scale factor (reconstruction units → mm); marks the model calibrated only if calibrated=True")
    calibrated: bool = False
    bustPlane: dict[str, list[float]] | None = None
    baseThickness: float = 0.0
    hollowWallThickness: float | None = None
    decimateTo: int | None = None


class PlanRequest(BaseModel):
    captureSessionIds: list[str]
    objective: ObjectiveName = "visual"


class ExperimentCreate(BaseModel):
    name: str
    config: dict[str, Any]
