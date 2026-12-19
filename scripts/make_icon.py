"""Generate crisp multi-resolution Windows .ico and favicon for AutoLitho Studio.

Design: Deep carbon obsidian (#09090B) rounded reticle square with hairline zinc
frame, precision lithography alignment crosshairs, and cleanroom safelight amber
(#E5A00D) corner serif reticle marks.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def make_icon() -> Path:
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)

    # Carbon obsidian plate with hairline border
    dr.rounded_rectangle([18, 18, 494, 494], radius=76, fill=(9, 9, 11, 255), outline=(48, 48, 58, 255), width=10)
    # Subtle inner reticle frame
    dr.rounded_rectangle([54, 54, 458, 458], radius=44, fill=(18, 18, 22, 255), outline=(38, 38, 46, 255), width=4)

    # Subtle wafer alignment crosshairs
    dr.line([(256, 78), (256, 434)], fill=(46, 46, 56, 255), width=4)
    dr.line([(78, 256), (434, 256)], fill=(46, 46, 56, 255), width=4)

    # Central H-bar chrome silicon structure (zinc-silver)
    chrome = (212, 212, 218, 255)
    dr.rectangle([136, 136, 196, 376], fill=chrome)
    dr.rectangle([316, 136, 376, 376], fill=chrome)
    dr.rectangle([196, 226, 316, 286], fill=chrome)

    # Cleanroom Safelight Amber (#E5A00D) OPC corner serifs!
    amber = (229, 160, 13, 255)
    s = 44
    serifs = [
        (104, 104), (184, 104), (284, 104), (364, 104),
        (104, 364), (184, 364), (284, 364), (364, 364),
    ]
    for sx, sy in serifs:
        dr.rectangle([sx, sy, sx + s, sy + s], fill=amber)

    # Crisp emerald wafer center alignment dot
    dr.ellipse([240, 240, 272, 272], fill=(34, 178, 108, 255), outline=(9, 9, 11, 255), width=4)

    ico_path = ROOT / "frontend" / "autolitho.ico"
    png_path = ROOT / "frontend" / "autolitho_icon.png"
    img.save(png_path, format="PNG")
    img.save(ico_path, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"Generated icon: {ico_path} ({ico_path.stat().st_size} bytes)")
    return ico_path


if __name__ == "__main__":
    make_icon()
