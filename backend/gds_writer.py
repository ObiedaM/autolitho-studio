"""Zero-dependency pure-Python binary GDSII (.gds) exporter.

Writes spec-compliant GDSII stream files (1 nm database unit, 1 um user unit)
that open directly in Synopsys S-Litho, Proteus LX, Custom Compiler, and KLayout.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Iterable, List, Tuple

from .layouts.library import RectFeature

_GDS_INT32_MAX = 2_000_000_000


def _sanitize_gds_name(text: str, default: str = "AUTOLITHO_MASK") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_$-]+", "_", str(text or "")).strip("_")[:32]
    return cleaned or default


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
    raw = _sanitize_gds_name(text).encode("ascii", errors="ignore")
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
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            return
        if x1 <= x0 or y1 <= y0:
            return
        ix0 = max(-_GDS_INT32_MAX, min(_GDS_INT32_MAX, int(round(x0))))
        iy0 = max(-_GDS_INT32_MAX, min(_GDS_INT32_MAX, int(round(y0))))
        ix1 = max(-_GDS_INT32_MAX, min(_GDS_INT32_MAX, int(round(x1))))
        iy1 = max(-_GDS_INT32_MAX, min(_GDS_INT32_MAX, int(round(y1))))
        if ix1 <= ix0 or iy1 <= iy0:
            return
        pts: List[Tuple[int, int]] = [
            (ix0, iy0),
            (ix1, iy0),
            (ix1, iy1),
            (ix0, iy1),
            (ix0, iy0),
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
