from __future__ import annotations

import contextlib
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
from app.storage import LocalStorage, getStorage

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


def uploadOut(upload: Upload) -> UploadOut:
    return UploadOut.model_validate(upload).model_copy(update={"directUpload": "uploadId" in (upload.backendState or {})})


def expectedPartSize(upload: Upload, partNumber: int) -> int:
    expectedParts = -(-upload.totalBytes // upload.chunkBytes)
    if not 1 <= partNumber <= expectedParts:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"part number must be in 1..{expectedParts}")
    return upload.chunkBytes if partNumber < expectedParts else upload.totalBytes - upload.chunkBytes * (expectedParts - 1)


@router.post("", response_model=UploadOut, status_code=201)
def createUpload(body: UploadCreate, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> UploadOut:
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
    return uploadOut(upload)


@router.get("/{uploadId}", response_model=UploadOut)
def getUpload(uploadId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> UploadOut:
    return uploadOut(ownedUpload(uploadId, user, db))


# Direct upload: the client PUTs the part to object storage itself, so large videos never pass through the API
@router.post("/{uploadId}/parts/{partNumber}/url")
def partUploadUrl(uploadId: str, partNumber: int, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> dict:
    upload = ownedUpload(uploadId, user, db)
    if upload.status != "open":
        raise HTTPException(status.HTTP_409_CONFLICT, f"upload is {upload.status}")
    expectedPartSize(upload, partNumber)
    url = getStorage().partUploadUrl(upload.backendState, partNumber)
    if url is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "this server takes parts through PUT /uploads/{id}/parts/{n}")
    return {"url": url}


@router.post("/{uploadId}/parts/{partNumber}/confirm", response_model=UploadOut)
def confirmPart(uploadId: str, partNumber: int, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> UploadOut:
    upload = ownedUpload(uploadId, user, db)
    expectedSize = expectedPartSize(upload, partNumber)
    stored = next((p for p in getStorage().uploadedParts(upload.backendState) if p["partNumber"] == partNumber), None)
    if stored is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"part {partNumber} has not reached storage")
    if stored["size"] != expectedSize:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"part {partNumber} has {stored['size']} bytes, expected {expectedSize}")
    upload.receivedParts = sorted({*upload.receivedParts, partNumber})
    db.commit()
    return uploadOut(upload)


# Parts are idempotent: re-sending a part after a dropped connection overwrites it
@router.put("/{uploadId}/parts/{partNumber}", response_model=UploadOut)
async def putPart(uploadId: str, partNumber: int, request: Request, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> UploadOut:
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
    return uploadOut(upload)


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


# The serverless API has no ffprobe, so videos spooled from object storage are probed with OpenCV
def probeVideoWithOpenCv(path: Path) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("video stream could not be opened")
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if width <= 0 or height <= 0 or not capture.read()[0]:
            raise ValueError("video has no decodable frames")
        return {"width": width, "height": height, "durationMs": frames / fps * 1000.0 if fps > 0 and frames > 0 else None}
    finally:
        capture.release()


# Reads the stored object once: hashes it and probes it from a local copy
def hashAndProbe(key: str, kind: str, filename: str) -> tuple[str, dict]:
    storage = getStorage()
    digest = hashlib.sha256()
    if isinstance(storage, LocalStorage):
        path = storage.resolve(key)
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest(), probeMedia(path, kind)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / PurePosixPath(filename).name
        with contextlib.closing(storage.openStream(key)) as stream, path.open("wb") as handle:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
                handle.write(chunk)
        return digest.hexdigest(), probeMedia(path, kind) if kind == "image" else probeVideoWithOpenCv(path)


@router.post("/{uploadId}/complete", response_model=ObservationOut)
def completeUpload(uploadId: str, db: Session = Depends(getDb), user: User = Depends(currentUser)) -> Observation:
    upload = ownedUpload(uploadId, user, db)
    if upload.status != "open":
        raise HTTPException(status.HTTP_409_CONFLICT, f"upload is {upload.status}")
    storage = getStorage()
    expectedParts = -(-upload.totalBytes // upload.chunkBytes)
    parts = storage.uploadedParts(upload.backendState)
    missing = sorted(set(range(1, expectedParts + 1)) - {p["partNumber"] for p in parts})
    if missing:
        raise HTTPException(status.HTTP_409_CONFLICT, f"missing parts {missing[:20]}")
    storage.completeMultipart(upload.backendState, parts)
    key = upload.backendState["key"]

    def reject(code: int, detail: str) -> HTTPException:
        storage.delete(key)
        upload.status = "rejected"
        db.commit()
        return HTTPException(code, detail)

    if sniffKind(storage.readRange(key, 0, 16)) != allowedTypes[upload.contentType]:
        raise reject(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"file content does not match {upload.contentType}")
    kind = allowedTypes[upload.contentType]
    try:
        sha256, media = hashAndProbe(key, kind, upload.filename)
    except (subprocess.CalledProcessError, OSError, ValueError, IndexError) as error:
        raise reject(status.HTTP_422_UNPROCESSABLE_ENTITY, f"media could not be decoded: {error}") from error
    observation = Observation(captureSessionId=upload.captureSessionId, kind=kind, filename=upload.filename, storageKey=key, contentType=upload.contentType, sizeBytes=upload.totalBytes, sha256=sha256, sensorMetadata=upload.sensorMetadata, **media)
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
