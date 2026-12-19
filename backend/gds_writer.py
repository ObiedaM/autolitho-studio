"""Zero-dependency pure-Python binary GDSII (.gds) exporter.

Writes spec-compliant GDSII stream files (1 nm database unit, 1 um user unit)
that open directly in Synopsys S-Litho, Proteus LX, Custom Compiler, and KLayout.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Iterable, List, Tuple

from .layouts.library import RectFeature


def _record(rtype: int, dtype: int, payload: bytes = b"") -> bytes:
    length = 4 + len(payload)
    return struct.pack(">HBB", length, rtype, dtype) + payload


def _real8(value: float) -> bytes:
    """Encode IEEE float into 8-byte GDSII excess-64 base-16 floating point."""
    if value == 0.0:
        return b"\x00" * 8
    sign = 0x80 if value < 0 else 0x00
    v = abs(value)
    exp = 64
    while v >= 1.0:
        v /= 16.0
        exp += 1
    while v < 1.0 / 16.0:
        v *= 16.0
        exp -= 1
    mantissa = int(round(v * (1 << 56)))
    if mantissa == (1 << 56):
        mantissa >>= 4
        exp += 1
    b0 = sign | (exp & 0x7F)
    return bytes([b0]) + mantissa.to_bytes(7, "big")


def _pad_ascii(text: str) -> bytes:
    raw = text.encode("ascii")
    return raw if len(raw) % 2 == 0 else raw + b"\x00"


def write_gds(
    out_path: str | Path,
    rects: Iterable[RectFeature],
    target_rects: Iterable[RectFeature] = (),
    cell_name: str = "AUTOLITHO_MASK",
) -> Path:
    """Export mask rectangles on layer 0:0 (chrome) and 2:0 (cutouts), target on layer 1:0."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    chunks: List[bytes] = []
    # HEADER (v600)
    chunks.append(_record(0x00, 0x02, struct.pack(">H", 600)))
    # BGNLIB (12 int16 timestamps)
    chunks.append(_record(0x01, 0x02, struct.pack(">12H", 2026, 12, 15, 0, 0, 0, 2026, 12, 15, 0, 0, 0)))
    chunks.append(_record(0x02, 0x06, _pad_ascii("AUTOLITHO")))
    # UNITS: user unit = 1e-3 (1 nm per db unit), meter unit = 1e-9
    chunks.append(_record(0x03, 0x05, _real8(1e-3) + _real8(1e-9)))
    # BGNSTR
    chunks.append(_record(0x05, 0x02, struct.pack(">12H", 2026, 12, 15, 0, 0, 0, 2026, 12, 15, 0, 0, 0)))
    chunks.append(_record(0x06, 0x06, _pad_ascii(cell_name)))

    def _add_rect(r: RectFeature, layer: int) -> None:
        x0, y0, x1, y1 = r.bounds
        pts: List[Tuple[int, int]] = [
            (int(round(x0)), int(round(y0))),
            (int(round(x1)), int(round(y0))),
            (int(round(x1)), int(round(y1))),
            (int(round(x0)), int(round(y1))),
            (int(round(x0)), int(round(y0))),
        ]
        chunks.append(_record(0x08, 0x00))  # BOUNDARY
        chunks.append(_record(0x0D, 0x02, struct.pack(">H", layer)))  # LAYER
        chunks.append(_record(0x0E, 0x02, struct.pack(">H", 0)))      # DATATYPE
        xy = b"".join(struct.pack(">ii", x, y) for x, y in pts)
        chunks.append(_record(0x10, 0x03, xy))  # XY
        chunks.append(_record(0x11, 0x00))      # ENDEL

    for r in rects:
        _add_rect(r, 0 if r.polarity > 0 else 2)
    for r in target_rects:
        _add_rect(r, 1)

    chunks.append(_record(0x07, 0x00))  # ENDSTR
    chunks.append(_record(0x04, 0x00))  # ENDLIB

    out.write_bytes(b"".join(chunks))
    return out
