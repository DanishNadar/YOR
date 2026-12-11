from __future__ import annotations

from celery import Celery

from app.settings import getSettings

settings = getSettings()
celeryApp = Celery("yor", broker=settings.redisUrl, backend=settings.redisUrl)
# acks_late + reject_on_worker_lost: a crashed worker's job returns to the queue and resumes from checkpoints
celeryApp.conf.update(
    task_acks_late=True, task_reject_on_worker_lost=True, worker_prefetch_multiplier=1,
    task_default_queue="gpu", task_track_started=True, broker_connection_retry_on_startup=True,
)
