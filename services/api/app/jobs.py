from __future__ import annotations

import json
import mimetypes
import socket
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Artifact, JobEvent, JobStage, Metric, Observation, ProjectVersion, ReconstructionJob
from app.settings import getSettings
from app.storage import getStorage

workerId = f"{socket.gethostname()}:{threading.get_ident()}"
inlineExecutor: ThreadPoolExecutor | None = None


def utcNow() -> datetime:
    return datetime.now(timezone.utc)


def artifactPrefix(job: ReconstructionJob) -> str:
    return f"users/{job.ownerId}/projects/{job.projectId}/jobs/{job.id}"


class EventRecorder:
    def __init__(self, jobId: str):
        self.jobId = jobId
        self.lastProgressWrite: dict[str, float] = {}
        self.lastCancelCheck = 0.0
        self.cancelled = False
        self.lock = threading.Lock()

    # Progress events are throttled; stage/artifact/log events are always persisted
    def __call__(self, event: dict) -> None:
        now = time.monotonic()
        if event["type"] == "progress" and now - self.lastProgressWrite.get(event["stage"], 0) < 0.5:
            return
        if event["type"] == "log" and event.get("level") == "debug":
            return
        self.lastProgressWrite[event.get("stage", "")] = now
        with self.lock, SessionLocal() as db:
            job = db.get(ReconstructionJob, self.jobId)
            db.add(JobEvent(jobId=self.jobId, type=event["type"], payload=json.loads(json.dumps(event, default=str))))
            job.heartbeatAt = utcNow()
            if event["type"] in ("progress", "stage") and event.get("stage"):
                stage = db.scalar(select(JobStage).where(JobStage.jobId == self.jobId, JobStage.name == event["stage"]))
                if stage is None:
                    stage = JobStage(jobId=self.jobId, name=event["stage"], status="running")
                    db.add(stage)
                if event["type"] == "stage":
                    stage.status = event["status"]
                    stage.runtimeSeconds = event.get("runtimeSeconds")
                    stage.peakRssBytes = event.get("peakRssBytes")
                    if event["status"] in ("completed", "cached"):
                        stage.progress = 1.0
                else:
                    stage.progress = event.get("progress")
                    stage.message = event.get("message")
                job.currentStage = event["stage"]
                job.progress = event.get("progress") if event["type"] == "progress" else job.progress
            db.commit()

    def shouldCancel(self) -> bool:
        now = time.monotonic()
        if now - self.lastCancelCheck > 1.0:
            self.lastCancelCheck = now
            with SessionLocal() as db:
                self.cancelled = bool(db.scalar(select(ReconstructionJob.cancelRequested).where(ReconstructionJob.id == self.jobId)))
        return self.cancelled


def stageInputs(db: Session, job: ReconstructionJob, inputDir: Path) -> list[Path]:
    storage = getStorage()
    paths = []
    observations = db.scalars(select(Observation).where(Observation.id.in_(job.inputObservationIds))).all()
    for index, observation in enumerate(sorted(observations, key=lambda o: o.createdAt)):
        target = inputDir / f"{index:05d}_{Path(observation.filename).name}"
        if not target.exists():
            storage.getFile(observation.storageKey, target)
        paths.append(target)
    return paths


def recordResults(db: Session, job: ReconstructionJob, workDir: Path, summary: dict) -> None:
    storage = getStorage()
    artifacts = json.loads((workDir / "artifacts.json").read_text()) if (workDir / "artifacts.json").exists() else []
    db.query(Artifact).filter(Artifact.jobId == job.id).delete()
    for record in artifacts:
        key = f"{artifactPrefix(job)}/{record['path']}"
        storage.putFile(key, workDir / record["path"], mimetypes.guess_type(record["path"])[0])
        meta = {k: v for k, v in record.items() if k not in ("kind", "path", "stage", "bytes")}
        db.add(Artifact(jobId=job.id, kind=record["kind"], stage=record["stage"], relativePath=record["path"], storageKey=key, sizeBytes=record["bytes"], meta=meta))
    db.query(Metric).filter(Metric.jobId == job.id).delete()
    result = summary.get("result", {})
    giy = result.get("giy")
    if giy:
        db.add(Metric(jobId=job.id, name="giyProxy", value=giy["giy"], isProxy=True, details=giy))
    sfm = result.get("sfm")
    if sfm:
        db.add(Metric(jobId=job.id, name="meanReprojectionError", value=sfm["meanReprojectionErrorPx"], unit="px", details=sfm))
        db.add(Metric(jobId=job.id, name="registeredImages", value=sfm["registeredImages"], details={"input": sfm["inputImages"]}))
    for stage in summary.get("stages", []):
        if stage.get("runtimeSeconds") is not None:
            db.add(Metric(jobId=job.id, name=f"runtime.{stage['name']}", value=stage["runtimeSeconds"], unit="s", details={"peakRssBytes": stage.get("peakRssBytes")}))
    latest = db.scalar(select(ProjectVersion).where(ProjectVersion.projectId == job.projectId).order_by(ProjectVersion.number.desc()))
    db.add(ProjectVersion(projectId=job.projectId, number=(latest.number + 1) if latest else 1, jobId=job.id, parentId=latest.id if latest else None, observationCount=len(job.inputObservationIds), note=f"{job.mode} / {job.profile}"))


# Remote workers lose their run directory: keep the native meshes (exports, refinement) and the .yor archive in storage
def persistRunState(job: ReconstructionJob, runDir: Path) -> None:
    from yor.core.archive import writeArchive

    storage = getStorage()
    names = sorted(path.name for path in (runDir / "meshes").glob("*.npz"))
    for name in names:
        storage.putFile(f"{artifactPrefix(job)}/run/meshes/{name}", runDir / "meshes" / name)
    index = runDir / "meshes" / "npz-index.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(names))
    storage.putFile(f"{artifactPrefix(job)}/run/meshes/npz-index.json", index, "application/json")
    archivePath = runDir.parent / f"{job.id}.yor"
    writeArchive(runDir, archivePath, job.projectId, history=[{"jobId": job.id, "mode": job.mode, "attempt": job.attempt}], reproducibility=job.config)
    storage.putFile(f"{artifactPrefix(job)}/{job.id}.yor", archivePath, "application/zip")


def restoreRunMeshes(job: ReconstructionJob, runDir: Path) -> None:
    storage = getStorage()
    index = storage.getFile(f"{artifactPrefix(job)}/run/meshes/npz-index.json", runDir / "meshes" / "npz-index.json")
    for name in json.loads(index.read_text()):
        storage.getFile(f"{artifactPrefix(job)}/run/meshes/{name}", runDir / "meshes" / name)


def executeJob(jobId: str) -> str:
    from yor.pipeline.context import JobCancelled, JobContext, StageError

    settings = getSettings()
    with SessionLocal() as db:
        job = db.get(ReconstructionJob, jobId)
        if job is None or job.status in ("completed", "cancelled"):
            return job.status if job else "missing"
        job.status, job.startedAt, job.workerId, job.heartbeatAt, job.error = "running", utcNow(), workerId, utcNow(), None
        db.commit()
        workDir = settings.workRoot / jobId
        recorder = EventRecorder(jobId)
        try:
            inputs = stageInputs(db, job, workDir / "inputs")
            context = JobContext(workDir / "run", jobId, job.config, onEvent=recorder, shouldCancel=recorder.shouldCancel)
            if job.mode == "progressive":
                from yor.pipeline.progressive import runProgressive

                previous = None
                if job.parentVersionId:
                    parent = db.get(ProjectVersion, job.parentVersionId)
                    previous = settings.workRoot / parent.jobId / "run" if parent else None
                    if previous is not None and not previous.exists():
                        restoreRunMeshes(db.get(ReconstructionJob, parent.jobId), previous)
                summary = runProgressive(context, inputs, previous)
            else:
                from yor.pipeline.modes import runPipeline

                summary = runPipeline(job.mode, inputs, context)
            recordResults(db, job, workDir / "run", summary)
            if settings.taskBackend in ("sandbox", "celery"):
                persistRunState(job, workDir / "run")
            job.status, job.summary, job.progress = "completed", json.loads(json.dumps(summary["result"], default=str)), 1.0
        except JobCancelled:
            job.status = "cancelled"
        except StageError as error:
            job.status, job.error, job.actionableError = "failed", str(error), error.actionable
        except Exception as error:
            job.status, job.error = "failed", f"{type(error).__name__}: {error}"
            (workDir / "worker_traceback.txt").write_text(traceback.format_exc())
        job.finishedAt = utcNow()
        db.add(JobEvent(jobId=jobId, type="status", payload={"status": job.status, "error": job.error}))
        db.commit()
        return job.status


def dispatchJob(jobId: str) -> None:
    settings = getSettings()
    if settings.taskBackend == "celery":
        from app.celeryApp import celeryApp

        celeryApp.send_task("yor.runJob", args=[jobId], queue="gpu")
    elif settings.taskBackend == "sandbox":
        from app.sandboxRunner import dispatchToSandbox

        try:
            sandboxName = dispatchToSandbox(jobId)
            with SessionLocal() as db:
                db.add(JobEvent(jobId=jobId, type="log", payload={"level": "info", "message": f"started worker sandbox {sandboxName}"}))
                db.commit()
        except Exception as error:
            with SessionLocal() as db:
                job = db.get(ReconstructionJob, jobId)
                job.status, job.finishedAt = "failed", utcNow()
                job.error = f"could not start a worker sandbox: {type(error).__name__}: {error}"
                job.actionableError = "Vercel Sandbox refused to start the job; the error names the reason. On the Hobby plan the usual causes are the monthly sandbox allowance (resets monthly) or the snapshot storage cap."
                db.add(JobEvent(jobId=jobId, type="status", payload={"status": "failed", "error": job.error}))
                db.commit()
    else:
        global inlineExecutor
        if inlineExecutor is None:
            inlineExecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yor-job")
        inlineExecutor.submit(executeJob, jobId)


# Worker recovery: jobs whose worker stopped heart-beating are re-queued; completed stages resume from checkpoints
def requeueStaleJobs(staleAfter: timedelta = timedelta(minutes=15)) -> list[str]:
    with SessionLocal() as db:
        cutoff = utcNow() - staleAfter
        stale = db.scalars(select(ReconstructionJob).where(ReconstructionJob.status == "running")).all()
        requeued = []
        for job in stale:
            heartbeat = job.heartbeatAt.replace(tzinfo=timezone.utc) if job.heartbeatAt and job.heartbeatAt.tzinfo is None else job.heartbeatAt
            if heartbeat is None or heartbeat < cutoff or getSettings().taskBackend == "inline":
                job.status, job.attempt = "queued", job.attempt + 1
                db.add(JobEvent(jobId=job.id, type="status", payload={"status": "requeued", "reason": "worker heartbeat lost"}))
                requeued.append(job.id)
        db.commit()
    for jobId in requeued:
        dispatchJob(jobId)
    return requeued


# A sandbox is killed at its time limit without reporting back; such jobs are failed instead of shown as running forever
def expireOverdueJobs(db: Session, jobs: list[ReconstructionJob]) -> None:
    settings = getSettings()
    if settings.taskBackend != "sandbox":
        return
    cutoff = utcNow() - timedelta(minutes=settings.sandboxMinutes + 3)
    changed = False
    for job in jobs:
        startedAt = job.startedAt or job.createdAt
        if startedAt is not None and startedAt.tzinfo is None:
            startedAt = startedAt.replace(tzinfo=timezone.utc)
        if job.status in ("queued", "running") and startedAt is not None and startedAt < cutoff:
            job.status, job.finishedAt = "failed", utcNow()
            job.error = f"the worker stopped reporting before the job finished (sandbox limit {settings.sandboxMinutes} min)"
            job.actionableError = f"Jobs on Vercel Sandbox (Hobby) must finish within {settings.sandboxMinutes} minutes. Use the fast profile, fewer images or a shorter video."
            db.add(JobEvent(jobId=job.id, type="status", payload={"status": "failed", "error": job.error}))
            changed = True
    if changed:
        db.commit()


def activeJobCount(db: Session, ownerId: str) -> int:
    return db.scalar(select(func.count()).select_from(ReconstructionJob).where(ReconstructionJob.ownerId == ownerId, ReconstructionJob.status.in_(["queued", "running"]))) or 0


def executeExperiment(experimentId: str) -> str:
    from app.models import Experiment
    from yor.evaluation.experiments import runExperiment

    with SessionLocal() as db:
        experiment = db.get(Experiment, experimentId)
        experiment.status = "running"
        db.commit()
        try:
            config = dict(experiment.config)
            config.setdefault("name", f"{experiment.name}-{experiment.id[:8]}")
            config["output"] = str(getSettings().workRoot / "experiments")
            experiment.results = json.loads(json.dumps(runExperiment(config), default=str))
            experiment.status = "completed"
        except Exception as error:
            experiment.status, experiment.results = "failed", {"error": f"{type(error).__name__}: {error}"}
        db.commit()
        return experiment.status


def dispatchExperiment(experimentId: str) -> None:
    if getSettings().taskBackend == "celery":
        from app.celeryApp import celeryApp

        celeryApp.send_task("yor.runExperiment", args=[experimentId], queue="gpu")
    else:
        global inlineExecutor
        if inlineExecutor is None:
            inlineExecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yor-job")
        inlineExecutor.submit(executeExperiment, experimentId)
