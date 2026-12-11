from __future__ import annotations

import json
import os
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil


class JobCancelled(Exception):
    pass


class StageError(Exception):
    def __init__(self, stage: str, message: str, actionable: str | None = None):
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.actionable = actionable


@dataclass
class StageRecord:
    name: str
    status: str = "pending"
    startedAt: float | None = None
    finishedAt: float | None = None
    runtimeSeconds: float | None = None
    peakRssBytes: int | None = None
    progress: float | None = None
    message: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)


# Samples resident memory on a background thread so stage metrics reflect real peaks
class MemorySampler:
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak = 0
        self.process = psutil.Process(os.getpid())
        self.stopEvent = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self) -> None:
        while not self.stopEvent.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.stopEvent.wait(self.interval)

    def __enter__(self) -> MemorySampler:
        self.peak = self.process.memory_info().rss
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stopEvent.set()
        self.thread.join()


class JobContext:
    def __init__(self, workDir: Path, jobId: str, config: dict[str, Any], onEvent: Callable[[dict], None] | None = None, shouldCancel: Callable[[], bool] | None = None):
        self.workDir = Path(workDir)
        self.workDir.mkdir(parents=True, exist_ok=True)
        (self.workDir / "checkpoints").mkdir(exist_ok=True)
        (self.workDir / "logs").mkdir(exist_ok=True)
        self.jobId = jobId
        self.config = config
        self.onEvent = onEvent
        self.shouldCancelFn = shouldCancel
        self.stages: dict[str, StageRecord] = {}
        self.artifacts: list[dict[str, Any]] = self.loadArtifacts()
        self.logPath = self.workDir / "logs" / "job.jsonl"

    def path(self, *parts: str) -> Path:
        target = self.workDir.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def log(self, level: str, message: str, **extra: Any) -> None:
        record = {"time": time.time(), "jobId": self.jobId, "level": level, "message": message, **extra}
        with open(self.logPath, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        self.emit({"type": "log", **record})

    def emit(self, event: dict) -> None:
        if self.onEvent is not None:
            self.onEvent(event)

    def checkCancelled(self) -> None:
        if self.shouldCancelFn is not None and self.shouldCancelFn():
            raise JobCancelled(self.jobId)

    # progress=None means indeterminate (tool exposes no reliable percentage)
    def progress(self, stage: str, fraction: float | None, message: str = "") -> None:
        record = self.stages.setdefault(stage, StageRecord(stage))
        record.progress = fraction
        record.message = message
        self.emit({"type": "progress", "stage": stage, "progress": fraction, "message": message})
        self.checkCancelled()

    def checkpointPath(self, stage: str) -> Path:
        return self.workDir / "checkpoints" / f"{stage}.json"

    def completedOutputs(self, stage: str) -> dict | None:
        path = self.checkpointPath(stage)
        return json.loads(path.read_text()) if path.exists() else None

    # Runs a stage once: a completed checkpoint makes re-runs idempotent and lets a recovered worker resume
    def runStage(self, stage: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        cached = self.completedOutputs(stage)
        record = self.stages.setdefault(stage, StageRecord(stage))
        if cached is not None:
            record.status, record.outputs = "skipped-cached", cached
            self.emit({"type": "stage", "stage": stage, "status": "cached"})
            return cached
        self.checkCancelled()
        record.status, record.startedAt = "running", time.time()
        self.emit({"type": "stage", "stage": stage, "status": "running"})
        self.log("info", f"stage {stage} started")
        try:
            with MemorySampler() as sampler:
                outputs = fn() or {}
        except JobCancelled:
            record.status = "cancelled"
            self.emit({"type": "stage", "stage": stage, "status": "cancelled"})
            raise
        except Exception as error:
            record.status, record.message = "failed", str(error)
            self.log("error", f"stage {stage} failed", error=str(error), traceback=traceback.format_exc())
            self.emit({"type": "stage", "stage": stage, "status": "failed", "error": str(error)})
            raise
        record.finishedAt = time.time()
        record.runtimeSeconds = record.finishedAt - record.startedAt
        record.peakRssBytes = sampler.peak
        record.status, record.outputs, record.progress = "completed", outputs, 1.0
        self.checkpointPath(stage).write_text(json.dumps(outputs, default=str, indent=1))
        self.log("info", f"stage {stage} completed", runtimeSeconds=record.runtimeSeconds, peakRssBytes=sampler.peak)
        self.emit({"type": "stage", "stage": stage, "status": "completed", "runtimeSeconds": record.runtimeSeconds, "peakRssBytes": sampler.peak})
        return outputs

    def loadArtifacts(self) -> list[dict[str, Any]]:
        path = self.workDir / "artifacts.json"
        return json.loads(path.read_text()) if path.exists() else []

    def addArtifact(self, kind: str, path: Path, stage: str, **meta: Any) -> dict:
        relative = Path(path).resolve().relative_to(self.workDir.resolve()).as_posix()
        record = {"kind": kind, "path": relative, "stage": stage, "bytes": Path(path).stat().st_size, **meta}
        self.artifacts = [a for a in self.artifacts if a["path"] != relative] + [record]
        (self.workDir / "artifacts.json").write_text(json.dumps(self.artifacts, indent=1, default=str))
        self.emit({"type": "artifact", **record})
        return record

    def stageSummary(self) -> list[dict]:
        return [record.__dict__ for record in self.stages.values()]

    @contextmanager
    def timed(self, name: str):
        started = time.perf_counter()
        yield
        self.log("debug", f"{name} took {time.perf_counter() - started:.2f}s")
