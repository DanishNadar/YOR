from __future__ import annotations

import shutil
import time
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol
from urllib.parse import quote

from app.security import signPath
from app.settings import Settings, getSettings


def safeKey(key: str) -> str:
    pure = PurePosixPath(key)
    if pure.is_absolute() or ".." in pure.parts or "\\" in key:
        raise ValueError(f"unsafe storage key {key!r}")
    return pure.as_posix()


class Storage(Protocol):
    def putFile(self, key: str, path: Path, contentType: str | None = None) -> None: ...

    def getFile(self, key: str, destination: Path) -> Path: ...

    def delete(self, prefix: str) -> None: ...

    def signedUrl(self, key: str, filename: str | None = None) -> str: ...

    def startMultipart(self, key: str, contentType: str) -> dict: ...

    def putPart(self, state: dict, partNumber: int, data: BinaryIO) -> dict: ...

    def completeMultipart(self, state: dict, parts: list[dict]) -> None: ...

    def abortMultipart(self, state: dict) -> None: ...

    def openStream(self, key: str) -> BinaryIO: ...

    # Direct-to-storage uploads: a URL the client PUTs a part to, or None when parts must go through the API
    def partUploadUrl(self, state: dict, partNumber: int) -> str | None: ...

    def uploadedParts(self, state: dict) -> list[dict]: ...

    def readRange(self, key: str, start: int, end: int) -> bytes: ...


class LocalStorage:
    def __init__(self, settings: Settings):
        self.root = Path(settings.storageRoot)
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings

    def resolve(self, key: str) -> Path:
        target = (self.root / safeKey(key)).resolve()
        if self.root.resolve() not in target.parents:
            raise ValueError("storage key escapes root")
        return target

    def putFile(self, key: str, path: Path, contentType: str | None = None) -> None:
        target = self.resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def getFile(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.resolve(key), destination)
        return destination

    def openStream(self, key: str) -> BinaryIO:
        return open(self.resolve(key), "rb")

    def delete(self, prefix: str) -> None:
        target = self.resolve(prefix)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()

    def signedUrl(self, key: str, filename: str | None = None) -> str:
        expiresAt = int(time.time()) + self.settings.signedUrlSeconds
        suffix = f"&filename={quote(filename)}" if filename else ""
        return f"{self.settings.publicBaseUrl}/files/{quote(safeKey(key))}?expires={expiresAt}&signature={signPath(key, expiresAt)}{suffix}"

    def startMultipart(self, key: str, contentType: str) -> dict:
        partsDir = self.resolve(f"_uploads/{PurePosixPath(key).name}.parts")
        partsDir.mkdir(parents=True, exist_ok=True)
        return {"key": key, "partsDir": str(partsDir)}

    def putPart(self, state: dict, partNumber: int, data: BinaryIO) -> dict:
        partPath = Path(state["partsDir"]) / f"{partNumber:06d}"
        temporary = partPath.with_suffix(".tmp")
        size = 0
        with open(temporary, "wb") as sink:
            while chunk := data.read(1 << 20):
                size += len(chunk)
                sink.write(chunk)
        temporary.replace(partPath)
        return {"partNumber": partNumber, "size": size}

    def completeMultipart(self, state: dict, parts: list[dict]) -> None:
        target = self.resolve(state["key"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as sink:
            for part in sorted(parts, key=lambda p: p["partNumber"]):
                with open(Path(state["partsDir"]) / f"{part['partNumber']:06d}", "rb") as source:
                    shutil.copyfileobj(source, sink, 1 << 20)
        shutil.rmtree(state["partsDir"], ignore_errors=True)

    def abortMultipart(self, state: dict) -> None:
        shutil.rmtree(state["partsDir"], ignore_errors=True)

    def partUploadUrl(self, state: dict, partNumber: int) -> str | None:
        return None

    def uploadedParts(self, state: dict) -> list[dict]:
        return list(state.get("parts", []))

    def readRange(self, key: str, start: int, end: int) -> bytes:
        with open(self.resolve(key), "rb") as handle:
            handle.seek(start)
            return handle.read(end - start)


class S3Storage:
    def __init__(self, settings: Settings):
        import boto3
        from botocore.config import Config

        self.bucket = settings.s3Bucket
        self.settings = settings
        # Path-style SigV4: S3-compatible stores (Neon, MinIO) reject virtual-host names or SigV2 presigned URLs
        config = Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 4, "mode": "standard"})
        self.client = boto3.client("s3", endpoint_url=settings.s3Endpoint, aws_access_key_id=settings.s3AccessKey, aws_secret_access_key=settings.s3SecretKey, region_name=settings.s3Region, config=config)
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except Exception:
            self.client.create_bucket(Bucket=self.bucket)
        origins = [o.strip() for o in settings.corsOrigins.split(",") if o.strip()]
        if origins:
            # Browsers fetch artifacts and PUT upload parts straight to the bucket; ETag must be readable to confirm a part
            self.client.put_bucket_cors(Bucket=self.bucket, CORSConfiguration={"CORSRules": [{"AllowedOrigins": origins, "AllowedMethods": ["GET", "PUT", "HEAD"], "AllowedHeaders": ["*"], "ExposeHeaders": ["ETag"], "MaxAgeSeconds": 3600}]})

    def putFile(self, key: str, path: Path, contentType: str | None = None) -> None:
        self.client.upload_file(str(path), self.bucket, safeKey(key), ExtraArgs={"ContentType": contentType, "ServerSideEncryption": "AES256"} if contentType else {"ServerSideEncryption": "AES256"})

    def getFile(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, safeKey(key), str(destination))
        return destination

    def openStream(self, key: str) -> BinaryIO:
        return self.client.get_object(Bucket=self.bucket, Key=safeKey(key))["Body"]

    def delete(self, prefix: str) -> None:
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=safeKey(prefix)):
            objects = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if objects:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": objects})

    def signedUrl(self, key: str, filename: str | None = None) -> str:
        params = {"Bucket": self.bucket, "Key": safeKey(key)}
        if filename:
            params["ResponseContentDisposition"] = f'attachment; filename="{filename}"'
        return self.client.generate_presigned_url("get_object", Params=params, ExpiresIn=self.settings.signedUrlSeconds)

    def startMultipart(self, key: str, contentType: str) -> dict:
        response = self.client.create_multipart_upload(Bucket=self.bucket, Key=safeKey(key), ContentType=contentType, ServerSideEncryption="AES256")
        return {"key": key, "uploadId": response["UploadId"]}

    def putPart(self, state: dict, partNumber: int, data: BinaryIO) -> dict:
        body = data.read()
        response = self.client.upload_part(Bucket=self.bucket, Key=state["key"], UploadId=state["uploadId"], PartNumber=partNumber, Body=body)
        return {"partNumber": partNumber, "size": len(body), "etag": response["ETag"]}

    def completeMultipart(self, state: dict, parts: list[dict]) -> None:
        self.client.complete_multipart_upload(Bucket=self.bucket, Key=state["key"], UploadId=state["uploadId"], MultipartUpload={"Parts": [{"PartNumber": p["partNumber"], "ETag": p["etag"]} for p in sorted(parts, key=lambda p: p["partNumber"])]})

    def abortMultipart(self, state: dict) -> None:
        self.client.abort_multipart_upload(Bucket=self.bucket, Key=state["key"], UploadId=state["uploadId"])

    def partUploadUrl(self, state: dict, partNumber: int) -> str | None:
        return self.client.generate_presigned_url("upload_part", Params={"Bucket": self.bucket, "Key": safeKey(state["key"]), "UploadId": state["uploadId"], "PartNumber": partNumber}, ExpiresIn=self.settings.signedUrlSeconds)

    # The store, not the client, is the record of which parts arrived and how large they are
    def uploadedParts(self, state: dict) -> list[dict]:
        parts, marker = [], 0
        while True:
            page = self.client.list_parts(Bucket=self.bucket, Key=safeKey(state["key"]), UploadId=state["uploadId"], PartNumberMarker=marker)
            parts += [{"partNumber": p["PartNumber"], "size": p["Size"], "etag": p["ETag"]} for p in page.get("Parts", [])]
            if not page.get("IsTruncated"):
                return parts
            marker = page["NextPartNumberMarker"]

    def readRange(self, key: str, start: int, end: int) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=safeKey(key), Range=f"bytes={start}-{end - 1}")["Body"].read()


_storage: Storage | None = None


def getStorage() -> Storage:
    global _storage
    if _storage is None:
        settings = getSettings()
        _storage = S3Storage(settings) if settings.storageBackend == "s3" else LocalStorage(settings)
    return _storage
