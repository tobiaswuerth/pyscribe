"""PyScribe's icon, made by tools/icon.py: as the window, the taskbar and a tab show it."""

import runpy
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from repo_files import ROOT

from tools import icon

Pixels = npt.NDArray[np.uint8]


def _png_pixels(data: bytes) -> Pixels:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    position, chunks = 8, {}
    idat = b""
    while position < len(data):
        (length,) = struct.unpack(">I", data[position : position + 4])
        kind = data[position + 4 : position + 8]
        body = data[position + 8 : position + 8 + length]
        assert struct.unpack(">I", data[position + 8 + length : position + 12 + length])[0] == (
            zlib.crc32(kind + body)
        )
        chunks[kind] = body
        idat += body if kind == b"IDAT" else b""
        position += 12 + length
    width, height, depth, colour = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (depth, colour) == (8, 6)
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, 1 + 4 * width)
    assert not rows[:, 0].any(), "every row without a filter"
    return rows[:, 1:].reshape(height, width, 4)


def _ico_pixels(data: bytes) -> dict[int, Pixels]:
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind) == (0, 1)
    images = {}
    for entry in range(count):
        width, _, _, _, _, _, size, offset = struct.unpack(
            "<BBBBHHII", data[6 + 16 * entry : 22 + 16 * entry]
        )
        pixels = _png_pixels(data[offset : offset + size])
        assert pixels.shape[0] == (width or 256)
        images[pixels.shape[0]] = pixels
    return images


def test_the_icon_files_are_what_the_generator_draws() -> None:
    """Regenerate them with `python -m tools.icon` after changing it."""
    in_ico = _ico_pixels((ROOT / icon.ICO).read_bytes())
    in_png = _png_pixels((ROOT / icon.PNG).read_bytes())

    assert sorted(in_ico) == sorted(icon.SIZES)
    for size, pixels in in_ico.items():
        np.testing.assert_array_equal(pixels, icon.render(size))
    np.testing.assert_array_equal(in_png, icon.render(icon.PNG_SIZE))


@pytest.mark.parametrize("size", [16, 256])
def test_the_icon_is_opaque_inside_its_rounded_square_and_clear_in_its_corners(size: int) -> None:
    pixels = icon.render(size)

    assert pixels[0, 0, 3] == 0
    assert pixels[size // 2, size // 2, 3] == 255
    assert pixels[size // 2, size // 16, 3] > 0


def test_the_icon_shows_white_marks_on_its_background() -> None:
    pixels = icon.render(256).astype(int)

    whites = (pixels[..., :3].min(axis=-1) > 240) & (pixels[..., 3] == 255)
    assert 0.08 < whites.mean() < 0.4


def test_a_png_holds_the_pixels_it_was_given() -> None:
    pixels = np.random.default_rng(1).integers(0, 256, size=(5, 3, 4), dtype=np.uint8)

    np.testing.assert_array_equal(_png_pixels(icon.png(pixels)), pixels)


def test_an_icon_file_holds_each_size_it_was_given() -> None:
    sizes = (16, 256)

    images = _ico_pixels(icon.ico([icon.png(icon.render(size)) for size in sizes], sizes))

    assert sorted(images) == [16, 256]
    for size in sizes:
        np.testing.assert_array_equal(images[size], icon.render(size))


def test_the_generator_writes_the_icon_files_into_the_folder_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["icon.py", str(tmp_path)])

    runpy.run_path(str(ROOT / "tools" / "icon.py"), run_name="__main__")

    assert sorted(_ico_pixels((tmp_path / icon.ICO).read_bytes())) == sorted(icon.SIZES)
    np.testing.assert_array_equal(
        _png_pixels((tmp_path / icon.PNG).read_bytes()), icon.render(icon.PNG_SIZE)
    )
