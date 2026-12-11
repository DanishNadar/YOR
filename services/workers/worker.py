from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

from celery.signals import worker_ready  # noqa: E402

from app.celeryApp import celeryApp  # noqa: E402
from app.jobs import executeExperiment, executeJob, requeueStaleJobs  # noqa: E402


@celeryApp.task(name="yor.runJob", bind=True, acks_late=True, max_retries=2)
def runJob(self, jobId: str) -> str:
    return executeJob(jobId)


@celeryApp.task(name="yor.runExperiment", acks_late=True)
def runExperiment(experimentId: str) -> str:
    return executeExperiment(experimentId)


# On startup, reclaim jobs whose previous worker died mid-run
@worker_ready.connect
def recoverJobs(**_: object) -> None:
    requeueStaleJobs()


app = celeryApp
