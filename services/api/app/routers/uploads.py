from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.db import getDb
from app.models import CaptureSession, Observation, Upload, User
from app.schemas import ObservationOut, UploadCreate, UploadOut
from app.security import currentUser, ownedProject
from app.settings import getSettings
from app.storage import getStorage

router = APIRouter(prefix="/uploads", tags=["uploads"])

allowedTypes = {
    "image/jpeg": "image", "image/png": "image", "image/webp": "image", "image/heic": "image",
    "video/mp4": "video", "video/quicktime": "video", "video/webm": "video", "video/x-matroska": "video",
}
magicSignatures = [
    (b"\xff\xd8\xff", "image"), (b"\x89PNG\r\n\x1a\n", "image"), (b"RIFF", "image"), (b"\x1aE\xdf\xa3", "video"),
]


def sniffKind(header: bytes) -> str | None:
    for signature, kind in magicSignatures:
        if header.startswith(signature):
            return kind
    if header[4:8] == b"ftyp":
        brand = header[8:12]
        return "image" if brand in (b"heic", b"heix", b"mif1") else "video"
    return None


def sanitizeFilename(name: str) -> str:
    base = PurePosixPath(name.replace("\\", "/")).name
    cleaned = "".join(c for c in base if c.isalnum() or c in "._- ")[:200].strip()
    return cleaned or "upload"


def ownedUpload(uploadId: str, user: User, db: Session) -> Upload:
    upload = db.get(Upload, uploadId)
    if upload is None or upload.ownerId != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "upload not found")
    return upload


@router.post("", response_model=UploadOut, status_code=201)
def createUpload(body: UploadCreate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Upload:
    settings = getSettings()
    capture = db.get(CaptureSession, body.captureSessionId)
    if capture is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "capture session not found")
    ownedProject(capture.projectId, user, db)
    if body.contentType not in allowedTypes:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"unsupported content type {body.contentType}")
    if body.totalBytes > settings.maxUploadBytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "file exceeds the server upload limit")
    upload = Upload(ownerId=user.id, captureSessionId=capture.id, filename=sanitizeFilename(body.filename), contentType=body.contentType, totalBytes=body.totalBytes, chunkBytes=settings.uploadChunkBytes, receivedParts=[], sensorMetadata=body.sensorMetadata)
    db.add(upload)
    db.flush()
    key = f"users/{user.id}/projects/{capture.projectId}/observations/{upload.id}_{upload.filename}"
    upload.backendState = {**getStorage().startMultipart(key, body.contentType), "parts": []}
    db.commit()
    return upload


@router.get("/{uploadId}", response_model=UploadOut)
def getUpload(uploadId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Upload:
    return ownedUpload(uploadId, user, db)


# Parts are idempotent: re-sending a part after a dropped connection overwrites it
@router.put("/{uploadId}/parts/{partNumber}", response_model=UploadOut)
async def putPart(uploadId: str, partNumber: int, request: Request, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Upload:
    upload = ownedUpload(uploadId, user, db)
    if upload.status != "open":
        raise HTTPException(status.HTTP_409_CONFLICT, f"upload is {upload.status}")
    expectedParts = -(-upload.totalBytes // upload.chunkBytes)
    if not 1 <= partNumber <= expectedParts:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"part number must be in 1..{expectedParts}")
    with tempfile.SpooledTemporaryFile(max_size=upload.chunkBytes + 1024) as buffer:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > upload.chunkBytes:
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "part larger than chunkBytes")
            buffer.write(chunk)
        expectedSize = upload.chunkBytes if partNumber < expectedParts else upload.totalBytes - upload.chunkBytes * (expectedParts - 1)
        if size != expectedSize:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"part {partNumber} has {size} bytes, expected {expectedSize}")
        buffer.seek(0)
        record = getStorage().putPart(upload.backendState, partNumber, buffer)
    state = dict(upload.backendState)
    state["parts"] = [p for p in state.get("parts", []) if p["partNumber"] != partNumber] + [record]
    upload.backendState = state
    upload.receivedParts = sorted({*upload.receivedParts, partNumber})
    db.commit()
    return upload


def probeMedia(path: Path, kind: str) -> dict:
    if kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return {"width": image.width, "height": image.height}
    from yor.reconstruction.video import probeVideo

    info = probeVideo(path)
    return {"width": info.width, "height": info.height, "durationMs": info.durationMs}


@router.post("/{uploadId}/complete", response_model=ObservationOut)
def completeUpload(uploadId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Observation:
    upload = ownedUpload(uploadId, user, db)
    expectedParts = -(-upload.totalBytes // upload.chunkBytes)
    missing = sorted(set(range(1, expectedParts + 1)) - set(upload.receivedParts))
    if missing:
        raise HTTPException(status.HTTP_409_CONFLICT, f"missing parts {missing[:20]}")
    storage = getStorage()
    storage.completeMultipart(upload.backendState, upload.backendState["parts"])
    key = upload.backendState["key"]
    with tempfile.TemporaryDirectory() as directory:
        local = storage.getFile(key, Path(directory) / upload.filename)
        with open(local, "rb") as handle:
            kind = sniffKind(handle.read(16))
        expectedKind = allowedTypes[upload.contentType]
        if kind != expectedKind:
            storage.delete(key)
            upload.status = "rejected"
            db.commit()
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"file content does not match {upload.contentType}")
        digest = hashlib.sha256()
        with open(local, "rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        try:
            media = probeMedia(local, kind)
        except (subprocess.CalledProcessError, OSError, ValueError, IndexError) as error:
            storage.delete(key)
            upload.status = "rejected"
            db.commit()
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"media could not be decoded: {error}") from error
    observation = Observation(captureSessionId=upload.captureSessionId, kind=kind, filename=upload.filename, storageKey=key, contentType=upload.contentType, sizeBytes=upload.totalBytes, sha256=digest.hexdigest(), sensorMetadata=upload.sensorMetadata, **media)
    upload.status = "complete"
    db.add(observation)
    db.commit()
    return observation


@router.delete("/{uploadId}", status_code=204)
def abortUpload(uploadId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> None:
    upload = ownedUpload(uploadId, user, db)
    if upload.status == "open":
        getStorage().abortMultipart(upload.backendState)
    upload.status = "aborted"
    db.commit()
