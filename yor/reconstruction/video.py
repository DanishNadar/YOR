from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from yor.anomaly.quality import measureQuality, motionThumbnail, thumbnailChange

presetIntervalsMs = {"native": 0.0, "33.3ms": 33.333, "50ms": 50.0, "100ms": 100.0, "200ms": 200.0}
defaultIntervalMs = 50.0


@dataclass
class SamplingConfig:
    strategy: str = "interval"
    intervalMs: float = defaultIntervalMs
    adaptiveChangeThreshold: float = 0.02
    adaptiveMinGapMs: float = 33.0
    adaptiveMaxGapMs: float = 500.0
    maxLongSide: int | None = None
    imageFormat: str = "jpg"
    jpegQuality: int = 95
    startMs: float = 0.0
    endMs: float | None = None


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    durationMs: float
    frameCount: int
    averageFps: float
    variableFrameRate: bool
    rotationDeg: int
    codec: str
    timestampsMs: list[float] = field(default_factory=list, repr=False)


@dataclass
class ExtractedFrame:
    index: int
    sourceFrameIndex: int
    timestampMs: float
    path: str
    quality: dict[str, float]
    changeFromPrevious: float


@dataclass
class ExtractionResult:
    video: dict
    config: dict
    frames: list[ExtractedFrame]
    decodedFrames: int
    requestedSamples: int
    timestampSource: str
    notes: list[str]

    def toJson(self) -> str:
        return json.dumps({**{k: v for k, v in asdict(self).items() if k != "frames"}, "frames": [asdict(f) for f in self.frames]}, indent=1)


def findBinary(name: str) -> str:
    located = shutil.which(name)
    if located is None:
        try:
            import imageio_ffmpeg

            if name == "ffmpeg":
                return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
        raise FileNotFoundError(f"{name} not found on PATH")
    return located


# Reads presentation timestamps from the container without decoding pixels
def probeVideo(path: Path) -> VideoInfo:
    ffprobe = findBinary("ffprobe")
    streamInfo = json.loads(subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,codec_name,avg_frame_rate,r_frame_rate,duration:stream_side_data=rotation:stream_tags=rotate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout)["streams"][0]
    packetOutput = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    timestamps = sorted(float(line.strip().rstrip(",")) * 1000.0 for line in packetOutput.splitlines() if line.strip() and line.strip().rstrip(",") != "N/A")
    rotation = 0
    for sideData in streamInfo.get("side_data_list", []) or []:
        if "rotation" in sideData:
            rotation = int(sideData["rotation"])
    if "tags" in streamInfo and "rotate" in streamInfo["tags"]:
        rotation = int(streamInfo["tags"]["rotate"])
    numerator, denominator = (streamInfo.get("avg_frame_rate") or "0/1").split("/")
    averageFps = float(numerator) / float(denominator) if float(denominator) else 0.0
    if timestamps:
        origin = timestamps[0]
        timestamps = [t - origin for t in timestamps]
    gaps = np.diff(timestamps) if len(timestamps) > 2 else np.array([0.0])
    variable = bool(len(gaps) > 2 and np.std(gaps) > 0.1 * max(np.mean(gaps), 1e-6))
    frameDuration = float(np.median(gaps)) if len(gaps) else 0.0
    durationMs = timestamps[-1] + frameDuration if timestamps else float(streamInfo.get("duration", 0)) * 1000.0
    return VideoInfo(str(path), int(streamInfo["width"]), int(streamInfo["height"]), durationMs, len(timestamps), averageFps, variable, rotation, streamInfo.get("codec_name", "unknown"), timestamps)


# Interval sampling: one frame per grid cell [k*Δ, (k+1)*Δ), the first decoded frame at or after k*Δ; never duplicates
def plannedSampleCount(info: VideoInfo, config: SamplingConfig) -> int:
    if config.strategy == "native" or config.intervalMs <= 0:
        return info.frameCount
    endMs = min(config.endMs or info.durationMs, info.durationMs)
    return int(np.floor(max(0.0, endMs - config.startMs) / config.intervalMs)) + 1


def extractFrames(videoPath: Path, outputDir: Path, config: SamplingConfig, onProgress: Callable[[int, int], None] | None = None, shouldCancel: Callable[[], bool] | None = None) -> ExtractionResult:
    videoPath = Path(videoPath)
    outputDir = Path(outputDir)
    outputDir.mkdir(parents=True, exist_ok=True)
    info = probeVideo(videoPath)
    notes: list[str] = []
    capture = cv2.VideoCapture(str(videoPath))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {videoPath}")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    requested = plannedSampleCount(info, config)
    if config.strategy == "interval" and info.averageFps > 0 and config.intervalMs < 1000.0 / info.averageFps - 1e-3:
        notes.append(f"interval {config.intervalMs:.1f} ms is shorter than the source frame period {1000.0 / info.averageFps:.1f} ms; every source frame is used once and no frames are duplicated")
    endMs = config.endMs if config.endMs is not None else float("inf")
    frames: list[ExtractedFrame] = []
    nextSlot = 0
    decoded = 0
    previousThumb: np.ndarray | None = None
    lastKeptThumb: np.ndarray | None = None
    lastKeptMs = -1e18
    accumulatedChange = 0.0
    timestampSource = "container_pts" if info.timestampsMs else "decoder_position"
    while True:
        if shouldCancel is not None and shouldCancel():
            raise InterruptedError("extraction cancelled")
        ok, frame = capture.read()
        if not ok:
            break
        if decoded < len(info.timestampsMs):
            timestampMs = info.timestampsMs[decoded]
        else:
            timestampMs = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if decoded == len(info.timestampsMs) and info.timestampsMs:
                notes.append("decoder produced more frames than container packets; remaining timestamps come from decoder position")
                timestampSource = "mixed"
        decoded += 1
        if onProgress is not None and decoded % 30 == 0:
            onProgress(decoded, max(info.frameCount, decoded))
        if timestampMs < config.startMs:
            continue
        if timestampMs > endMs:
            break
        thumb = motionThumbnail(frame)
        change = thumbnailChange(thumb, previousThumb) if previousThumb is not None else 0.0
        previousThumb = thumb
        keep = False
        if config.strategy == "native" or config.intervalMs <= 0:
            keep = True
        elif config.strategy == "interval":
            slot = int(np.floor((timestampMs - config.startMs + 1e-6) / config.intervalMs))
            if slot >= nextSlot:
                keep = True
                nextSlot = slot + 1
        elif config.strategy == "adaptive":
            accumulatedChange = thumbnailChange(thumb, lastKeptThumb) if lastKeptThumb is not None else float("inf")
            gap = timestampMs - lastKeptMs
            keep = gap >= config.adaptiveMaxGapMs or (gap >= config.adaptiveMinGapMs and accumulatedChange >= config.adaptiveChangeThreshold)
        else:
            raise ValueError(f"unknown sampling strategy {config.strategy}")
        if not keep:
            continue
        if config.maxLongSide and max(frame.shape[:2]) > config.maxLongSide:
            scale = config.maxLongSide / max(frame.shape[:2])
            frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        framePath = outputDir / f"frame_{len(frames):06d}_{int(round(timestampMs)):09d}ms.{config.imageFormat}"
        params = [cv2.IMWRITE_JPEG_QUALITY, config.jpegQuality] if config.imageFormat == "jpg" else []
        if not cv2.imwrite(str(framePath), frame, params):
            raise RuntimeError(f"failed to write {framePath}")
        frames.append(ExtractedFrame(len(frames), decoded - 1, round(timestampMs, 3), framePath.name, measureQuality(frame).asDict(), round(change, 5)))
        lastKeptThumb = thumb
        lastKeptMs = timestampMs
    capture.release()
    if onProgress is not None:
        onProgress(decoded, decoded)
    if decoded != info.frameCount and info.frameCount:
        notes.append(f"decoded {decoded} frames but container lists {info.frameCount} packets")
    infoDict = {k: v for k, v in asdict(info).items() if k != "timestampsMs"}
    result = ExtractionResult(infoDict, asdict(config), frames, decoded, requested, timestampSource, notes)
    (outputDir / "extraction.json").write_text(result.toJson())
    return result
