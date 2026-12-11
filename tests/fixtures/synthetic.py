import numpy as np
import cv2


# Deterministic textured frames with a slow pan; synthetic fixture for math tests, not model verification
def texturedSequence(count: int, width: int = 320, height: int = 240, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height * 2, width * 3, 3), np.uint8)
    for _ in range(400):
        center = (int(rng.integers(0, canvas.shape[1])), int(rng.integers(0, canvas.shape[0])))
        color = tuple(int(c) for c in rng.integers(40, 230, 3))
        if rng.random() < 0.5:
            cv2.circle(canvas, center, int(rng.integers(4, 30)), color, -1)
        else:
            cv2.rectangle(canvas, center, (center[0] + int(rng.integers(5, 40)), center[1] + int(rng.integers(5, 40))), color, -1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    frames = []
    for i in range(count):
        x = int(i * (canvas.shape[1] - width) / max(1, count - 1))
        frames.append(canvas[height // 2:height // 2 + height, x:x + width].copy())
    return frames


def writeVideo(path, frames: list[np.ndarray], fps: float) -> None:
    import subprocess
    import shutil

    height, width = frames[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    process = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)], stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode test video")
