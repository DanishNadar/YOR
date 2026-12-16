# Runs reconstruction jobs in Vercel Sandbox microVMs started from the worker snapshot (scripts/build_worker_snapshot.py)
from __future__ import annotations

import io
import json
import os
import tarfile
from datetime import timedelta
from pathlib import Path

from app.settings import Settings, getSettings


# The deployed function's own `app` and `yor` packages, so a job always runs the code version that accepted it
def codeArchive() -> bytes:
    import app
    import yor

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for package in (app, yor):
            root = Path(package.__file__).parent
            archive.add(root, arcname=root.name, filter=lambda info: None if "__pycache__" in info.name else info)
    return buffer.getvalue()


def workerEnvironment(settings: Settings) -> dict[str, str]:
    home = settings.sandboxHome
    environment = {
        "YOR_DATABASEURL": settings.databaseUrl,
        "YOR_STORAGEBACKEND": settings.storageBackend,
        # Tells executeJob it is a remote worker, so it stores the meshes and archive the API needs later
        "YOR_TASKBACKEND": "sandbox",
        "YOR_S3BUCKET": settings.s3Bucket,
        "YOR_S3REGION": settings.s3Region,
        "YOR_CORSORIGINS": settings.corsOrigins,
        "YOR_WORKROOT": f"{home}/jobs",
        "YOR_MODEL_DIR": f"{home}/models",
        "YOR_THIRD_PARTY_DIR": f"{home}/third_party",
        "YOR_ALLOW_NONCOMMERCIAL": os.environ.get("YOR_ALLOW_NONCOMMERCIAL", "0"),
        "PYTHONPATH": f"{home}/job-code",
        "PYTHONUNBUFFERED": "1",
        "PATH": f"{home}/venv/bin:/usr/local/bin:/usr/bin:/bin",
    }
    for name, value in (("YOR_S3ENDPOINT", settings.s3Endpoint), ("YOR_S3ACCESSKEY", settings.s3AccessKey), ("YOR_S3SECRETKEY", settings.s3SecretKey)):
        if value:
            environment[name] = value
    return environment


# A fresh sandbox from the worker snapshot holding this deployment's code; the caller decides what to run in it
def startWorker(tag: str):
    from vercel.sandbox import SandboxResources, SnapshotSource
    from vercel.sandbox.sync import create_sandbox

    settings = getSettings()
    if not settings.sandboxSnapshotId:
        raise RuntimeError("YOR_SANDBOXSNAPSHOTID is not set: build the worker with scripts/build_worker_snapshot.py")
    box = create_sandbox(
        source=SnapshotSource(snapshot_id=settings.sandboxSnapshotId),
        resources=SandboxResources(vcpus=settings.sandboxVcpus, memory=settings.sandboxVcpus * 2048),
        execution_time_limit=timedelta(minutes=settings.sandboxMinutes),
        tags={"yor": tag},
        # Not persistent: a stopped job sandbox must not leave a multi-GB snapshot behind (Hobby caps snapshot storage)
        persistent=False,
    )
    home = settings.sandboxHome
    box.fs.write_bytes(f"{home}/job-code.tar.gz", codeArchive())
    box.run_command("bash", ["-c", f"rm -rf {home}/job-code && mkdir -p {home}/job-code && tar -xzf {home}/job-code.tar.gz -C {home}/job-code"], check=True)
    return box


# Starts the job and returns without waiting; the sandbox reports progress through the database like any worker
def dispatchToSandbox(jobId: str) -> str:
    settings = getSettings()
    box = startWorker(f"job-{jobId}")
    runJob = f"{settings.sandboxHome}/venv/bin/python -c 'import sys; from app.jobs import executeJob; print(executeJob(sys.argv[1]))' {jobId}"
    # Power off when the job ends so an idle sandbox does not hold memory until its time limit
    box.create_command("bash", ["-c", f"{runJob} > {settings.sandboxHome}/job.log 2>&1; sudo poweroff"], env=workerEnvironment(settings))
    return box.name


# Exports need open3d and friends, which only the worker has; the call waits for the result (seconds, not minutes)
def exportInSandbox(jobId: str, request: dict) -> dict:
    from app.exports import ExportError

    settings = getSettings()
    box = startWorker(f"export-{jobId}")
    try:
        completed = box.run_command(f"{settings.sandboxHome}/venv/bin/python", ["-m", "app.exports", jobId, json.dumps(request)], env=workerEnvironment(settings), capture_output=True)
    finally:
        box.stop()
    output = (completed.stdout or b"").decode(errors="replace")
    line = next((l for l in output.splitlines() if l.startswith("YOR_EXPORT_RESULT=")), None)
    if line is None:
        detail = ((completed.stderr or b"").decode(errors="replace") or output).strip().splitlines()[-1:] or ["no output"]
        raise ExportError(500, f"export worker failed (exit {completed.returncode}): {detail[0]}")
    result = json.loads(line.split("=", 1)[1])
    if not result["ok"]:
        raise ExportError(result["statusCode"], result["detail"])
    return result["result"]
