from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from yor.models.registry import availability, modelSpecs

imageExtensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
videoExtensions = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
reconstructionModes = ["single-view", "scene", "multi-image", "video", "face", "dynamic", "progressive"]


@dataclass
class InputSummary:
    images: int = 0
    videos: int = 0
    videoDurationMs: float = 0.0
    faceDetected: bool | None = None
    motionScore: float | None = None
    meanSharpness: float | None = None
    intendedOutput: str = "visual"


@dataclass
class Recommendation:
    mode: str
    model: str | None
    reasons: list[str]
    alternatives: list[dict] = field(default_factory=list)
    blocked: list[dict] = field(default_factory=list)

    def asDict(self) -> dict:
        return asdict(self)


def summarizeInputs(paths: list[Path], intendedOutput: str = "visual", probeContent: bool = True) -> InputSummary:
    summary = InputSummary(intendedOutput=intendedOutput)
    sharpness = []
    for path in paths:
        suffix = Path(path).suffix.lower()
        if suffix in imageExtensions:
            summary.images += 1
            if probeContent and len(sharpness) < 8:
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    sharpness.append(float(cv2.Laplacian(cv2.resize(image, (640, round(640 * image.shape[0] / image.shape[1]))), cv2.CV_32F).var()))
        elif suffix in videoExtensions:
            summary.videos += 1
            if probeContent:
                from yor.reconstruction.video import probeVideo

                info = probeVideo(Path(path))
                summary.videoDurationMs += info.durationMs
                summary.motionScore = estimateSceneMotion(Path(path))
    summary.meanSharpness = float(np.mean(sharpness)) if sharpness else None
    return summary


# Residual motion after compensating a global homography: high values mean independently moving content
def estimateSceneMotion(videoPath: Path, samples: int = 8) -> float:
    capture = cv2.VideoCapture(str(videoPath))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    residuals = []
    previous = None
    for index in np.linspace(0, total - 1, samples).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(cv2.resize(frame, (320, round(320 * frame.shape[0] / frame.shape[1]))), cv2.COLOR_BGR2GRAY)
        if previous is not None:
            points = cv2.goodFeaturesToTrack(previous, 300, 0.01, 7)
            if points is not None and len(points) >= 8:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
                good = status.ravel() == 1
                if good.sum() >= 8:
                    _, inliers = cv2.findHomography(points[good], moved[good], cv2.RANSAC, 3.0)
                    if inliers is not None:
                        residuals.append(1.0 - inliers.mean())
        previous = gray
    capture.release()
    return float(np.mean(residuals)) if residuals else 0.0


def modeAvailable(mode: str) -> tuple[bool, list[str]]:
    required = {"single-view": ["triposr"], "scene": ["moge2-vits"], "multi-image": ["colmap"], "video": ["colmap"], "face": ["colmap", "mediapipe-face"], "dynamic": ["moge2-vits"], "progressive": ["colmap"]}[mode]
    reasons = []
    for modelId in required:
        status = availability(modelSpecs[modelId])
        if not status["available"]:
            reasons += [f"{modelId}: {r}" for r in status["blockedReasons"]]
    return not reasons, reasons


def recommend(summary: InputSummary) -> Recommendation:
    reasons: list[str] = []
    observations = summary.images + summary.videos
    if observations == 0:
        raise ValueError("no images or videos supplied")
    if summary.videos:
        if summary.motionScore is not None and summary.motionScore > 0.35:
            mode, model = "dynamic", "moge2-vits"
            reasons.append(f"{summary.motionScore:.0%} of tracked features disagree with a single global motion: scene contains moving content")
        elif summary.faceDetected:
            mode, model = "face", "colmap"
            reasons.append("video with a detected face: facial scanning pipeline with landmark masks")
        else:
            mode, model = "video", "colmap"
            reasons.append(f"{summary.videoDurationMs / 1000:.1f} s of video: timestamp-sampled multi-view reconstruction")
    elif summary.images == 1:
        if summary.intendedOutput in {"spatial"}:
            mode, model = "scene", "moge2-vits"
            reasons.append("one image of an environment: monocular geometry (visible surfaces only)")
        else:
            mode, model = "single-view", "triposr"
            reasons.append("one image of an object: generative image-to-mesh; unseen surfaces will be marked generative")
    else:
        mode, model = ("face", "colmap") if summary.faceDetected else ("multi-image", "colmap")
        reasons.append(f"{summary.images} images: structure-from-motion with dense stereo")
        if summary.images < 5:
            reasons.append("fewer than 5 images: expect incomplete coverage; completion will be labelled")
    if summary.meanSharpness is not None and summary.meanSharpness < 30:
        reasons.append("inputs look blurry (low Laplacian variance); anomaly detection will down-weight them")
    available, blockers = modeAvailable(mode)
    alternatives, blocked = [], []
    for candidate in reconstructionModes:
        if candidate == mode:
            continue
        ok, why = modeAvailable(candidate)
        (alternatives if ok else blocked).append({"mode": candidate, **({} if ok else {"reasons": why})})
    if not available:
        blocked.insert(0, {"mode": mode, "reasons": blockers})
        reasons.append(f"recommended mode {mode} is unavailable on this server")
    return Recommendation(mode, model, reasons, alternatives, blocked)
