from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import SessionLocal, getDb
from app.jobs import activeJobCount, artifactPrefix, dispatchJob, expireOverdueJobs, restoreRunMeshes
from app.models import Artifact, CaptureSession, ExportRecord, JobEvent, Metric, Observation, ProjectVersion, ReconstructionJob, User
from app.schemas import ArtifactOut, ExportRequest, JobOut, MetricOut, PlanRequest, ReconstructionCreate, RefineRequest
from app.security import currentUser, ownedJob, ownedProject
from app.settings import getSettings
from app.storage import getStorage

router = APIRouter(tags=["reconstructions"])


def resolveObservations(db: Session, projectId: str, observationIds: list[str] | None, captureSessionIds: list[str] | None) -> list[Observation]:
    query = select(Observation).join(CaptureSession).where(CaptureSession.projectId == projectId)
    if observationIds:
        query = query.where(Observation.id.in_(observationIds))
    elif captureSessionIds:
        query = query.where(Observation.captureSessionId.in_(captureSessionIds))
    observations = list(db.scalars(query.order_by(Observation.createdAt)))
    if not observations:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "no observations selected; upload images or video first")
    return observations


def planFromRecords(observations: list[Observation], objective: str, subjectType: str) -> dict:
    from yor.pipeline.planner import InputSummary, recommend

    summary = InputSummary(
        images=sum(o.kind == "image" for o in observations), videos=sum(o.kind == "video" for o in observations),
        videoDurationMs=sum(o.durationMs or 0 for o in observations), faceDetected=subjectType == "face", intendedOutput=objective,
    )
    return recommend(summary).asDict()


@router.post("/projects/{projectId}/plan")
def plan(projectId: str, body: PlanRequest, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    project = ownedProject(projectId, user, db)
    return planFromRecords(resolveObservations(db, project.id, None, body.captureSessionIds), body.objective, project.subjectType)


def createJob(db: Session, user: User, projectId: str, mode: str, profile: str, objective: str, observations: list[Observation], options: dict, idempotencyKey: str | None, parentVersionId: str | None = None) -> ReconstructionJob:
    from yor.pipeline.profiles import resolveConfig

    if activeJobCount(db, user.id) >= getSettings().maxConcurrentJobsPerUser:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "too many active jobs; wait for one to finish or cancel it")
    try:
        config = resolveConfig(profile, objective, options)
    except ValueError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from error
    job = ReconstructionJob(projectId=projectId, ownerId=user.id, mode=mode, profile=profile, objective=objective, config=config, inputObservationIds=[o.id for o in observations], idempotencyKey=idempotencyKey, parentVersionId=parentVersionId)
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.scalar(select(ReconstructionJob).where(ReconstructionJob.ownerId == user.id, ReconstructionJob.idempotencyKey == idempotencyKey))
        return existing
    dispatchJob(job.id)
    return job


@router.post("/projects/{projectId}/reconstructions", response_model=JobOut, status_code=202)
def createReconstruction(projectId: str, body: ReconstructionCreate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> ReconstructionJob:
    from yor.pipeline.planner import modeAvailable

    project = ownedProject(projectId, user, db)
    observations = resolveObservations(db, project.id, body.observationIds, body.captureSessionIds)
    mode = body.mode
    if mode == "auto":
        mode = planFromRecords(observations, body.objective, project.subjectType)["mode"]
    if mode != "progressive":
        available, reasons = modeAvailable(mode)
        if not available:
            raise HTTPException(status.HTTP_409_CONFLICT, {"message": f"mode {mode} is unavailable on this server", "reasons": reasons})
    return createJob(db, user, project.id, mode, body.profile, body.objective, observations, body.options, body.idempotencyKey)


# Progressive refinement: new job over all observations so far, fused against the latest version as prior
@router.post("/projects/{projectId}/refine", response_model=JobOut, status_code=202)
def refine(projectId: str, body: RefineRequest, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> ReconstructionJob:
    project = ownedProject(projectId, user, db)
    observations = resolveObservations(db, project.id, None, body.captureSessionIds)
    latest = db.scalar(select(ProjectVersion).where(ProjectVersion.projectId == project.id).order_by(ProjectVersion.number.desc()))
    return createJob(db, user, project.id, "progressive", body.profile, body.objective, observations, {}, None, latest.id if latest else None)


@router.get("/projects/{projectId}/reconstructions", response_model=list[JobOut])
def listJobs(projectId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[ReconstructionJob]:
    project = ownedProject(projectId, user, db)
    jobs = list(db.scalars(select(ReconstructionJob).where(ReconstructionJob.projectId == project.id).order_by(ReconstructionJob.createdAt.desc())))
    expireOverdueJobs(db, jobs)
    return jobs


@router.get("/reconstructions/{jobId}", response_model=JobOut)
def getJob(jobId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> ReconstructionJob:
    job = ownedJob(jobId, user, db)
    expireOverdueJobs(db, [job])
    return job


@router.post("/reconstructions/{jobId}/cancel", response_model=JobOut)
def cancelJob(jobId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> ReconstructionJob:
    job = ownedJob(jobId, user, db)
    if job.status in ("completed", "failed", "cancelled"):
        raise HTTPException(status.HTTP_409_CONFLICT, f"job already {job.status}")
    job.cancelRequested = True
    if job.status == "queued":
        job.status = "cancelled"
    db.commit()
    return job


# Retries reuse the work directory, so stages completed before the failure are not recomputed
@router.post("/reconstructions/{jobId}/retry", response_model=JobOut, status_code=202)
def retryJob(jobId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> ReconstructionJob:
    job = ownedJob(jobId, user, db)
    if job.status not in ("failed", "cancelled"):
        raise HTTPException(status.HTTP_409_CONFLICT, "only failed or cancelled jobs can be retried")
    job.status, job.cancelRequested, job.error, job.actionableError, job.attempt = "queued", False, None, None, job.attempt + 1
    db.commit()
    dispatchJob(job.id)
    return job


@router.get("/reconstructions/{jobId}/events")
async def jobEvents(jobId: str, request: Request, after: int = 0, user: User = Depends(currentUser)) -> StreamingResponse:
    with SessionLocal() as db:
        ownedJob(jobId, user, db)

    async def stream():
        lastId = after
        while True:
            if await request.is_disconnected():
                return
            with SessionLocal() as db:
                events = list(db.scalars(select(JobEvent).where(JobEvent.jobId == jobId, JobEvent.id > lastId).order_by(JobEvent.id).limit(200)))
                jobStatus = db.scalar(select(ReconstructionJob.status).where(ReconstructionJob.id == jobId))
            for event in events:
                lastId = event.id
                yield f"id: {event.id}\nevent: {event.type}\ndata: {json.dumps(event.payload, default=str)}\n\n"
            if jobStatus in ("completed", "failed", "cancelled") and not events:
                yield f"event: end\ndata: {json.dumps({'status': jobStatus})}\n\n"
                return
            yield ": keep-alive\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/reconstructions/{jobId}/artifacts", response_model=list[ArtifactOut])
def listArtifacts(jobId: str, kind: str | None = None, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[ArtifactOut]:
    job = ownedJob(jobId, user, db)
    storage = getStorage()
    artifacts = [a for a in job.artifacts if kind is None or a.kind == kind]
    return [ArtifactOut.model_validate(a).model_copy(update={"url": storage.signedUrl(a.storageKey, Path(a.relativePath).name)}) for a in artifacts]


@router.get("/reconstructions/{jobId}/metrics", response_model=list[MetricOut])
def listMetrics(jobId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> list[Metric]:
    ownedJob(jobId, user, db)
    return list(db.scalars(select(Metric).where(Metric.jobId == jobId)))


@router.get("/reconstructions/{jobId}/files/{path:path}")
def jobFile(jobId: str, path: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    job = ownedJob(jobId, user, db)
    artifact = db.scalar(select(Artifact).where(Artifact.jobId == job.id, Artifact.relativePath == path))
    if artifact is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "artifact not found")
    with getStorage().openStream(artifact.storageKey) as handle:
        return json.loads(handle.read()) if path.endswith(".json") else {"url": getStorage().signedUrl(artifact.storageKey)}


# Fabrication export: optional scaling, bust cut, hollowing and decimation, followed by a printability report
@router.post("/reconstructions/{jobId}/exports", status_code=201)
def createExport(jobId: str, body: ExportRequest, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    import numpy as np

    from yor.core.representation import GeometryBundle, Units
    from yor.reconstruction.export import exportMesh
    from yor.reconstruction.fabrication import bustWithFlatBase, decimate, hollow, printabilityReport, scaleToUnits

    job = ownedJob(jobId, user, db)
    if job.status != "completed":
        raise HTTPException(status.HTTP_409_CONFLICT, "job has not completed")
    runDir = getSettings().workRoot / job.id / "run" / "meshes"
    if not runDir.exists():
        try:
            restoreRunMeshes(job, runDir.parent)
        except Exception as error:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no stored meshes for this job: {error}") from error
    # Exported variant names map to <variant>.npz (completed, measured-only, scene) or <variant>_optimized.npz (primary mesh)
    if body.variant:
        candidates = [path for path in (runDir / f"{body.variant}.npz", runDir / f"{body.variant}_optimized.npz") if path.exists()][:1]
    else:
        candidates = sorted(runDir.glob("*_optimized.npz")) or sorted(runDir.glob("*_completed.npz")) or sorted(runDir.glob("scene_surface.npz"))
    if not candidates:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no exportable mesh for this job (work directory may have been purged)")
    mesh = GeometryBundle.load(candidates[0])
    if body.scaleToMm:
        scaleToUnits(mesh, body.scaleToMm, Units.MILLIMETER, "user-supplied scale factor" + ("" if body.calibrated else " (uncalibrated)"), body.calibrated)
    if body.bustPlane:
        mesh = bustWithFlatBase(mesh, np.array(body.bustPlane["origin"]), np.array(body.bustPlane["normal"]), body.baseThickness)
    if body.decimateTo:
        mesh = decimate(mesh, body.decimateTo)
    if body.hollowWallThickness:
        try:
            mesh = hollow(mesh, body.hollowWallThickness)
        except ValueError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(error)) from error
    report = printabilityReport(mesh, minWallThickness=body.hollowWallThickness, checkSelfIntersection=len(mesh.faces) < 400000)
    export = ExportRecord(jobId=job.id, format=body.format, options=body.model_dump(), report=report.asDict())
    db.add(export)
    db.flush()
    with tempfile.TemporaryDirectory() as directory:
        written = exportMesh(mesh, Path(directory) / f"export_{export.id}", [body.format])
        meshPath = written[0]
        key = f"{artifactPrefix(job)}/exports/{meshPath.name}"
        getStorage().putFile(key, meshPath)
        artifact = Artifact(jobId=job.id, kind="export", stage="export", relativePath=f"exports/{meshPath.name}", storageKey=key, sizeBytes=meshPath.stat().st_size, meta={"format": body.format, "printReady": report.printReady})
        db.add(artifact)
        db.flush()
        export.artifactId = artifact.id
    db.commit()
    return {"exportId": export.id, "url": getStorage().signedUrl(key, meshPath.name), "report": report.asDict()}


@router.get("/reconstructions/{jobId}/archive")
def exportProjectArchive(jobId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    from yor.core.archive import writeArchive

    job = ownedJob(jobId, user, db)
    runDir = getSettings().workRoot / job.id / "run"
    if not runDir.exists():
        # Remote workers write the archive when the job completes
        key = f"{artifactPrefix(job)}/{job.id}.yor"
        try:
            getStorage().readRange(key, 0, 1)
        except Exception as error:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no archive for this job") from error
        return {"url": getStorage().signedUrl(key, f"{job.id}.yor")}
    with tempfile.TemporaryDirectory() as directory:
        archivePath = Path(directory) / f"{job.id}.yor"
        writeArchive(runDir, archivePath, job.projectId, history=[{"jobId": job.id, "mode": job.mode, "attempt": job.attempt}], reproducibility=job.config)
        key = f"{artifactPrefix(job)}/{job.id}.yor"
        getStorage().putFile(key, archivePath, "application/zip")
    return {"url": getStorage().signedUrl(key, f"{job.id}.yor")}
