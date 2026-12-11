"""PyScribe's icon: a sound wave that turns into lines of text, on a rounded blue square.

`python -m tools.icon [folder]` writes the files (into the checkout by default);
tests/test_tools_icon.py checks that they hold what `render` draws.
"""

import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import numpy.typing as npt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("src/pyscribe/ui/assets")
ICO = ASSETS / "pyscribe.ico"
PNG = ASSETS / "pyscribe.png"
SIZES = (16, 24, 32, 48, 64, 128, 256)
"""What Windows picks from for the title bar, Alt+Tab, the taskbar and its zoom levels."""
PNG_SIZE = 256

TOP = np.array([59.0, 130.0, 246.0])
BOTTOM = np.array([29.0, 78.0, 216.0])
MARK = np.array([255.0, 255.0, 255.0])
SQUARE = (0.5, 0.5, 0.47, 0.47, 0.21)
"""Centre x and y, half width and height, corner radius, in units of the icon's side."""
WAVE = tuple((x, 0.5, 0.04, half, 0.04) for x, half in ((0.25, 0.1), (0.36, 0.22), (0.47, 0.15)))
TEXT = ((0.7, 0.37, 0.11, 0.04, 0.04), (0.7, 0.5, 0.11, 0.04, 0.04), (0.65, 0.63, 0.06, 0.04, 0.04))

Box = tuple[float, float, float, float, float]
Grid = npt.NDArray[np.float64]


def _distance(box: Box, x: Grid, y: Grid) -> Grid:
    """Distance to a rounded box's edge, down to -radius inside: all a pixel's coverage needs."""
    cx, cy, half_w, half_h, radius = box
    qx = np.abs(x - cx) - (half_w - radius)
    qy = np.abs(y - cy) - (half_h - radius)
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) - radius


def _coverage(distance: Grid, size: int) -> Grid:
    return np.clip(0.5 - distance * size, 0.0, 1.0)


def render(size: int) -> npt.NDArray[np.uint8]:
    centres = (np.arange(size, dtype=np.float64) + 0.5) / size
    x, y = np.meshgrid(centres, centres)
    square = _coverage(_distance(SQUARE, x, y), size)
    marks = np.zeros_like(square)
    for box in (*WAVE, *TEXT):
        marks = np.maximum(marks, _coverage(_distance(box, x, y), size))
    shade = y[..., None]
    background = TOP * (1.0 - shade) + BOTTOM * shade
    colour = background * (1.0 - marks[..., None]) + MARK * marks[..., None]
    alpha = square[..., None] * 255.0
    return np.rint(np.concatenate([colour, alpha], axis=-1)).astype(np.uint8)


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(pixels: npt.NDArray[np.uint8]) -> bytes:
    height, width, _ = pixels.shape
    rows = np.concatenate([np.zeros((height, 1), dtype=np.uint8), pixels.reshape(height, -1)], 1)
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", header),
            _chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)),
            _chunk(b"IEND", b""),
        ]
    )


def ico(images: list[bytes], sizes: tuple[int, ...]) -> bytes:
    """Windows icons hold PNG images since Vista."""
    offset = 6 + 16 * len(images)
    entries = []
    for size, image in zip(sizes, images, strict=True):
        side = size % 256
        entries.append(struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(image), offset))
        offset += len(image)
    return struct.pack("<HHH", 0, 1, len(images)) + b"".join(entries) + b"".join(images)


def main(args: list[str]) -> None:
    root = Path(args[0]) if args else ROOT
    (root / ASSETS).mkdir(parents=True, exist_ok=True)
    (root / ICO).write_bytes(ico([png(render(size)) for size in SIZES], SIZES))
    (root / PNG).write_bytes(png(render(PNG_SIZE)))


if __name__ == "__main__":
    main(sys.argv[1:])
