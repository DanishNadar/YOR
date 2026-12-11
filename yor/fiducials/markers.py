from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

tagFamily = "tag36h11"
arucoDictionary = cv2.aruco.DICT_APRILTAG_36h11
# 36h11: 6x6 data cells plus a 1-cell black border on each side; the page supplies the white quiet zone
cellsWithBorder = 8


@dataclass
class MarkerSpec:
    markerId: int
    sizeMm: float
    centerMm: tuple[float, float]


@dataclass
class MarkerBoard:
    family: str
    markers: list[MarkerSpec]
    pageWidthMm: float
    pageHeightMm: float
    dpi: int

    def toJson(self) -> str:
        return json.dumps({**asdict(self), "markers": [asdict(m) for m in self.markers]}, indent=2)

    @classmethod
    def fromJson(cls, text: str) -> MarkerBoard:
        payload = json.loads(text)
        payload["markers"] = [MarkerSpec(m["markerId"], m["sizeMm"], tuple(m["centerMm"])) for m in payload["markers"]]
        return cls(**payload)

    def cornerPositionsMm(self) -> dict[int, np.ndarray]:
        corners = {}
        for marker in self.markers:
            half = marker.sizeMm / 2
            cx, cy = marker.centerMm
            # Same order as detector output: top-left, top-right, bottom-right, bottom-left (board plane z = 0)
            corners[marker.markerId] = np.array([[cx - half, cy - half, 0], [cx + half, cy - half, 0], [cx + half, cy + half, 0], [cx - half, cy + half, 0]], dtype=np.float64)
        return corners


# The black-bordered square (what detectors report as corners) has edge length sizeMm
def renderMarker(markerId: int, pixelsPerCell: int = 40) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(arucoDictionary)
    return cv2.aruco.generateImageMarker(dictionary, markerId, cellsWithBorder * pixelsPerCell)


def renderBoard(markerIds: list[int], sizeMm: float = 30.0, columns: int = 3, spacingMm: float = 15.0, marginMm: float = 15.0, dpi: int = 300) -> tuple[np.ndarray, MarkerBoard]:
    pxPerMm = dpi / 25.4
    rows = int(np.ceil(len(markerIds) / columns))
    pageWidthMm = 2 * marginMm + columns * sizeMm + (columns - 1) * spacingMm
    pageHeightMm = 2 * marginMm + rows * (sizeMm + 6) + (rows - 1) * spacingMm + 20
    canvas = np.full((round(pageHeightMm * pxPerMm), round(pageWidthMm * pxPerMm)), 255, np.uint8)
    markers = []
    for i, markerId in enumerate(markerIds):
        row, col = divmod(i, columns)
        leftMm = marginMm + col * (sizeMm + spacingMm)
        topMm = marginMm + row * (sizeMm + 6 + spacingMm)
        sidePx = round(sizeMm * pxPerMm)
        tile = cv2.resize(renderMarker(markerId), (sidePx, sidePx), interpolation=cv2.INTER_NEAREST)
        y0, x0 = round(topMm * pxPerMm), round(leftMm * pxPerMm)
        canvas[y0:y0 + sidePx, x0:x0 + sidePx] = tile
        cv2.putText(canvas, f"{tagFamily} #{markerId}  {sizeMm:g} mm", (x0, y0 + sidePx + round(4.5 * pxPerMm)), cv2.FONT_HERSHEY_SIMPLEX, 0.0045 * dpi, 0, max(1, dpi // 150))
        markers.append(MarkerSpec(markerId, sizeMm, (leftMm + sizeMm / 2, topMm + sizeMm / 2)))
    # 50 mm scale bar lets users verify the printer did not rescale the page
    barY = round((pageHeightMm - 10) * pxPerMm)
    barX = round(marginMm * pxPerMm)
    cv2.rectangle(canvas, (barX, barY - round(1.5 * pxPerMm)), (barX + round(50 * pxPerMm), barY), 0, -1)
    cv2.putText(canvas, "50 mm - verify after printing (print at 100%, no scaling)", (barX, barY + round(5 * pxPerMm)), cv2.FONT_HERSHEY_SIMPLEX, 0.0035 * dpi, 0, max(1, dpi // 150))
    return canvas, MarkerBoard(tagFamily, markers, pageWidthMm, pageHeightMm, dpi)


def saveBoard(outputDir: Path, markerIds: list[int], sizeMm: float = 30.0, dpi: int = 300) -> MarkerBoard:
    outputDir = Path(outputDir)
    outputDir.mkdir(parents=True, exist_ok=True)
    image, board = renderBoard(markerIds, sizeMm=sizeMm, dpi=dpi)
    cv2.imwrite(str(outputDir / "fiducial_board.png"), image)
    from PIL import Image

    Image.fromarray(image).save(outputDir / "fiducial_board.pdf", resolution=dpi)
    (outputDir / "fiducial_board.json").write_text(board.toJson())
    return board
