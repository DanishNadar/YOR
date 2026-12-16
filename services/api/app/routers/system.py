from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.db import getDb
from app.models import Experiment, User
from app.schemas import ExperimentCreate
from app.security import currentUser, verifySignature
from app.settings import getSettings
from app.storage import LocalStorage, getStorage

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/health/dependencies")
def dependencyHealth(db: Session = Depends(getDb)) -> dict:
    import importlib.util

    from yor.models.registry import cudaAvailable, workerCapabilities

    checks = {}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as error:
        checks["database"] = f"error: {error}"
    try:
        getStorage()
        checks["storage"] = f"ok ({getSettings().storageBackend})"
    except Exception as error:
        checks["storage"] = f"error: {error}"
    if getSettings().taskBackend == "celery":
        try:
            import redis

            redis.Redis.from_url(getSettings().redisUrl).ping()
            checks["redis"] = "ok"
        except Exception as error:
            checks["redis"] = f"error: {error}"
    checks["cuda"] = "available" if cudaAvailable() else "not available (CPU inference only)"
    worker = workerCapabilities()
    if worker is not None:
        # Models run in the job sandbox, not in this process: report what the worker snapshot probed
        checks["worker"] = "Vercel Sandbox snapshot"
        checks["ffmpeg"] = "ok" if worker.get("ffmpeg") else "missing"
        for module, present in worker.get("modules", {}).items():
            checks[module] = "ok" if present else "missing"
        return checks
    checks["ffmpeg"] = "ok" if shutil.which("ffmpeg") and shutil.which("ffprobe") else "missing"
    for module in ("torch", "pycolmap", "open3d", "mediapipe", "cv2"):
        checks[module] = "ok" if importlib.util.find_spec(module) else "missing"
    return checks


@router.get("/models")
def listModels() -> list[dict]:
    from yor.models.registry import availability, modelSpecs

    return [availability(spec) for spec in modelSpecs.values()]


@router.get("/profiles")
def listProfiles() -> dict:
    from yor.pipeline.profiles import objectives, profiles

    return {"profiles": profiles, "objectives": objectives}


# Serves local-storage objects for HMAC-signed URLs; S3 deployments use presigned URLs instead
@router.get("/files/{key:path}")
def signedFile(key: str, expires: int = Query(...), signature: str = Query(...), filename: str | None = None) -> FileResponse:
    storage = getStorage()
    if not isinstance(storage, LocalStorage):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "not served by this backend")
    if not verifySignature(key, expires, signature):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "signature invalid or expired")
    path = storage.resolve(key)
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "object not found")
    return FileResponse(path, filename=filename or Path(key).name)


# Experiments read server-side datasets; paths are confined to the configured datasets root
def datasetPath(relative: str) -> Path:
    root = getSettings().datasetsRoot.resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or not candidate.exists():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"dataset path must exist under the server datasets root ({relative!r})")
    return candidate


@router.post("/experiments", status_code=202)
def createExperiment(body: ExperimentCreate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    if getSettings().taskBackend == "sandbox":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "research experiments read datasets from the worker's disk; run them on a self-hosted worker (yor benchmark) instead of Vercel Sandbox")
    config = dict(body.config)
    if not isinstance(config.get("dataset"), dict) or not config.get("variants"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "config needs dataset.path and at least one variant")
    config["dataset"] = {**config["dataset"], "path": str(datasetPath(config["dataset"].get("path", "")))}
    if config.get("reference"):
        config["reference"] = str(datasetPath(config["reference"]))
    experiment = Experiment(ownerId=user.id, name=body.name, config=config)
    db.add(experiment)
    db.commit()
    from app.jobs import dispatchExperiment

    dispatchExperiment(experiment.id)
    return {"id": experiment.id, "status": experiment.status}


@router.get("/experiments")
def listExperiments(db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[dict]:
    return [{"id": e.id, "name": e.name, "status": e.status, "createdAt": e.createdAt, "results": e.results} for e in db.scalars(select(Experiment).where(Experiment.ownerId == user.id).order_by(Experiment.createdAt.desc()))]
