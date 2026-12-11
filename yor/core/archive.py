from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

archiveFormatVersion = 1
manifestName = "manifest.json"
# Categories mirror the artifact kinds stored per project
archiveCategories = (
    "observations/original", "observations/extracted", "observations/selected", "calibration", "fiducials",
    "landmarks", "masks", "anomaly", "poses", "depth", "pointclouds", "meshes", "textures", "metrics", "configs", "logs",
)
storedExtensions = {".jpg", ".jpeg", ".png", ".mp4", ".mov", ".webm", ".glb", ".npz", ".zip"}


class ArchiveError(Exception):
    pass


@dataclass
class ArchiveEntry:
    path: str
    sha256: str
    size: int
    category: str


@dataclass
class ArchiveManifest:
    projectId: str
    createdAt: str
    yorVersion: str
    entries: list[ArchiveEntry] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    reproducibility: dict[str, Any] = field(default_factory=dict)
    formatVersion: int = archiveFormatVersion

    def toJson(self) -> str:
        payload = dict(self.__dict__)
        payload["entries"] = [e.__dict__ for e in self.entries]
        return json.dumps(payload, indent=2)

    @classmethod
    def fromJson(cls, text: str) -> ArchiveManifest:
        payload = json.loads(text)
        payload["entries"] = [ArchiveEntry(**e) for e in payload.get("entries", [])]
        return cls(**payload)


def sha256File(path: Path, chunkSize: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunkSize):
            digest.update(chunk)
    return digest.hexdigest()


def isSafeMemberName(name: str) -> bool:
    pure = PurePosixPath(name)
    return not (pure.is_absolute() or ".." in pure.parts or "\\" in name or ":" in name or name.startswith("/"))


def writeArchive(sourceDir: Path, outputPath: Path, projectId: str, history: list[dict[str, Any]] | None = None, reproducibility: dict[str, Any] | None = None) -> ArchiveManifest:
    from yor import __version__

    sourceDir = Path(sourceDir)
    manifest = ArchiveManifest(projectId=projectId, createdAt=datetime.now(timezone.utc).isoformat(), yorVersion=__version__, history=history or [], reproducibility=reproducibility or {})
    files = sorted(p for p in sourceDir.rglob("*") if p.is_file())
    with zipfile.ZipFile(outputPath, "w", allowZip64=True) as archive:
        for filePath in files:
            relative = filePath.relative_to(sourceDir).as_posix()
            if relative == manifestName:
                continue
            category = next((c for c in archiveCategories if relative.startswith(c + "/")), "other")
            # Already-compressed media is stored, everything else deflated
            compression = zipfile.ZIP_STORED if filePath.suffix.lower() in storedExtensions else zipfile.ZIP_DEFLATED
            archive.write(filePath, relative, compress_type=compression)
            manifest.entries.append(ArchiveEntry(relative, sha256File(filePath), filePath.stat().st_size, category))
        archive.writestr(manifestName, manifest.toJson(), compress_type=zipfile.ZIP_DEFLATED)
    return manifest


def validateArchive(archivePath: Path, maxTotalBytes: int = 200 * 1024**3, maxCompressionRatio: float = 200.0) -> ArchiveManifest:
    with zipfile.ZipFile(archivePath) as archive:
        try:
            manifest = ArchiveManifest.fromJson(archive.read(manifestName).decode())
        except KeyError as error:
            raise ArchiveError("archive has no manifest.json") from error
        if manifest.formatVersion > archiveFormatVersion:
            raise ArchiveError(f"archive format {manifest.formatVersion} is newer than supported {archiveFormatVersion}")
        infos = {info.filename: info for info in archive.infolist()}
        totalSize = 0
        for info in infos.values():
            if not isSafeMemberName(info.filename):
                raise ArchiveError(f"unsafe member path: {info.filename}")
            if info.external_attr >> 28 == 0xA:
                raise ArchiveError(f"symlink members are not allowed: {info.filename}")
            totalSize += info.file_size
            if info.compress_size and info.file_size / info.compress_size > maxCompressionRatio:
                raise ArchiveError(f"suspicious compression ratio for {info.filename}")
        if totalSize > maxTotalBytes:
            raise ArchiveError("archive exceeds the configured size limit")
        listed = {e.path for e in manifest.entries}
        unlisted = set(infos) - listed - {manifestName}
        if unlisted:
            raise ArchiveError(f"members not in manifest: {sorted(unlisted)[:5]}")
        for entry in manifest.entries:
            if entry.path not in infos:
                raise ArchiveError(f"missing member: {entry.path}")
            digest = hashlib.sha256()
            with archive.open(entry.path) as handle:
                while chunk := handle.read(1 << 20):
                    digest.update(chunk)
            if digest.hexdigest() != entry.sha256:
                raise ArchiveError(f"checksum mismatch: {entry.path}")
    return manifest


def extractArchive(archivePath: Path, destination: Path) -> ArchiveManifest:
    manifest = validateArchive(archivePath)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archivePath) as archive:
        for entry in manifest.entries + [ArchiveEntry(manifestName, "", 0, "manifest")]:
            target = (destination / entry.path).resolve()
            if destination not in target.parents:
                raise ArchiveError(f"path escapes destination: {entry.path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry.path) as source, open(target, "wb") as sink:
                while chunk := source.read(1 << 20):
                    sink.write(chunk)
    return manifest
