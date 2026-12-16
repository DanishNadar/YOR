# Fabrication exports, run by the API process or, when it has no geometry libraries, inside a worker sandbox
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from sqlalchemy.orm import Session

from app.jobs import artifactPrefix, restoreRunMeshes
from app.models import Artifact, ExportRecord, ReconstructionJob
from app.schemas import ExportRequest
from app.settings import getSettings
from app.storage import getStorage


class ExportError(Exception):
    def __init__(self, statusCode: int, detail: str):
        super().__init__(detail)
        self.statusCode, self.detail = statusCode, detail


def performExport(db: Session, job: ReconstructionJob, body: ExportRequest) -> dict:
    import numpy as np

    from yor.core.representation import GeometryBundle, Units
    from yor.reconstruction.export import exportMesh
    from yor.reconstruction.fabrication import bustWithFlatBase, decimate, hollow, printabilityReport, scaleToUnits

    runDir = getSettings().workRoot / job.id / "run" / "meshes"
    if not runDir.exists():
        try:
            restoreRunMeshes(job, runDir.parent)
        except Exception as error:
            raise ExportError(404, f"no stored meshes for this job: {error}") from error
    # Exported variant names map to <variant>.npz (completed, measured-only, scene) or <variant>_optimized.npz (primary mesh)
    if body.variant:
        candidates = [path for path in (runDir / f"{body.variant}.npz", runDir / f"{body.variant}_optimized.npz") if path.exists()][:1]
    else:
        candidates = sorted(runDir.glob("*_optimized.npz")) or sorted(runDir.glob("*_completed.npz")) or sorted(runDir.glob("scene_surface.npz"))
    if not candidates:
        raise ExportError(404, "no exportable mesh for this job (work directory may have been purged)")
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
            raise ExportError(422, str(error)) from error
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


# Sandbox entry point: prints one JSON line the API turns back into its response
def exportFromWorker(jobId: str, requestJson: str) -> None:
    from app.db import SessionLocal

    with SessionLocal() as db:
        try:
            result = {"ok": True, "result": performExport(db, db.get(ReconstructionJob, jobId), ExportRequest.model_validate_json(requestJson))}
        except ExportError as error:
            result = {"ok": False, "statusCode": error.statusCode, "detail": error.detail}
    print("YOR_EXPORT_RESULT=" + json.dumps(result, default=str))


if __name__ == "__main__":
    exportFromWorker(sys.argv[1], sys.argv[2])
