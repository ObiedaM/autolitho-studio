"""Native Windows Desktop Application wrapper for AutoLitho Studio (PyWebView + Edge WebView2).

Features:
- Starts FastAPI silently on an ephemeral localhost port in a daemon thread
- Computes exact Windows work area (respecting taskbar) so the window NEVER opens crooked or off-screen
- Remembers exact window position & size in %LOCALAPPDATA%\\AutoLithoStudio\\window_state.json
- Clean dark carbon background (#09090B) with zero white flash on launch
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Tuple

import uvicorn
import webview

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import DATA_DIR, app as fastapi_app

WINDOW_STATE_FILE = DATA_DIR / "window_state.json"


def _get_windows_work_area() -> Tuple[int, int, int, int]:
    """Return (left, top, width, height) of primary monitor work area excluding taskbar."""
    if os.name == "nt":
        try:
            class RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

            rect = RECT()
            # SPI_GETWORKAREA = 0x0030
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                w = int(rect.right - rect.left)
                h = int(rect.bottom - rect.top)
                if w >= 800 and h >= 600:
                    return int(rect.left), int(rect.top), w, h
        except Exception:
            pass
    return 0, 0, 1366, 728


def _load_window_geometry() -> Tuple[int, int, int, int, bool]:
    """Return (x, y, width, height, maximized) clamped strictly inside the current desktop work area."""
    wa_x, wa_y, wa_w, wa_h = _get_windows_work_area()

    # Clean centered default: fits comfortably on 1366x768, 1920x1080, and 4K displays without ever looking crooked
    def_w = min(1380, max(1080, wa_w - 28))
    def_h = min(840, max(660, wa_h - 28))
    def_x = wa_x + max(0, (wa_w - def_w) // 2)
    def_y = wa_y + max(0, (wa_h - def_h) // 2)
    default_max = (wa_w <= 1400 or wa_h <= 800)

    if not WINDOW_STATE_FILE.exists():
        return def_x, def_y, def_w, def_h, default_max

    try:
        st = json.loads(WINDOW_STATE_FILE.read_text(encoding="utf-8"))
        w = max(1040, min(int(st.get("width", def_w)), wa_w))
        h = max(640, min(int(st.get("height", def_h)), wa_h))
        x = int(st.get("x", def_x))
        y = int(st.get("y", def_y))
        maximized = bool(st.get("maximized", False))
        # Clamp strictly inside visible desktop so unplugging an external monitor never leaves the window crooked or off-screen
        x = max(wa_x, min(x, wa_x + max(0, wa_w - w)))
        y = max(wa_y, min(y, wa_y + max(0, wa_h - h)))
        return x, y, w, h, maximized
    except Exception:
        return def_x, def_y, def_w, def_h, default_max


def _save_window_geometry(win: webview.Window) -> None:
    try:
        wa_x, wa_y, wa_w, wa_h = _get_windows_work_area()
        w = int(getattr(win, "width", 0) or 0)
        h = int(getattr(win, "height", 0) or 0)
        x = int(getattr(win, "x", wa_x) or wa_x)
        y = int(getattr(win, "y", wa_y) or wa_y)
        # Never overwrite saved state if window was minimized (-32000, -32000) or collapsed
        if x < -10000 or y < -10000 or w < 400 or h < 300:
            return
        maximized = (w >= wa_w - 16 and h >= wa_h - 16)
        prev = {}
        if WINDOW_STATE_FILE.exists():
            try:
                prev = json.loads(WINDOW_STATE_FILE.read_text(encoding="utf-8"))
            except Exception:
                prev = {}
        if maximized:
            # Preserve normal restored bounds instead of Windows' -8px maximized DWM border coords
            def_w = min(1380, max(1080, wa_w - 28))
            def_h = min(840, max(660, wa_h - 28))
            save_x = int(prev.get("x", wa_x + max(0, (wa_w - def_w) // 2)))
            save_y = int(prev.get("y", wa_y + max(0, (wa_h - def_h) // 2)))
            save_w = int(prev.get("width", def_w))
            save_h = int(prev.get("height", def_h))
        else:
            save_x, save_y, save_w, save_h = x, y, w, h
        WINDOW_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        WINDOW_STATE_FILE.write_text(
            json.dumps({"x": save_x, "y": save_y, "width": save_w, "height": save_h, "maximized": maximized}, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _find_free_port(preferred: int = 8088) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 8099


def _run_server(port: int) -> None:
    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.run()


def _wait_for_health(url: str, timeout: float = 12.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main() -> None:
    port = _find_free_port(8088)
    thread = threading.Thread(target=_run_server, args=(port,), daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    _wait_for_health(f"{base_url}/api/health", timeout=15.0)

    x, y, width, height, maximized = _load_window_geometry()
    win = webview.create_window(
        title="AutoLitho Studio",
        url=base_url,
        x=x,
        y=y,
        width=width,
        height=height,
        maximized=maximized,
        min_size=(1040, 640),
        background_color="#09090B",
        text_select=True,
    )
    win.events.closing += lambda: _save_window_geometry(win)
    webview_profile = DATA_DIR / "webview_profile"
    webview_profile.mkdir(parents=True, exist_ok=True)
    webview.start(debug=False, private_mode=False, storage_path=str(webview_profile))


if __name__ == "__main__":
    main()
