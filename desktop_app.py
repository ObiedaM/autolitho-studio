"""Native Windows Desktop Application wrapper for AutoLitho Studio (PyWebView + Edge WebView2 + Auto-Fallback).

Features:
- Proactively strips Windows Mark-of-the-Web (Zone.Identifier) from bundled DLLs BEFORE importing
  pythonnet/pywebview so Portable ZIP extracts downloaded from GitHub never crash on Python.Runtime.dll!
- Starts FastAPI silently on an ephemeral localhost port in a daemon thread
- Computes exact Windows work area (respecting taskbar) so the window NEVER opens crooked or off-screen
- Remembers exact window position & size in %LOCALAPPDATA%\\AutoLithoStudio\\window_state.json
- Automatic zero-crash fallback: if PyWebView / .NET / WebView2 fails on any locked-down or older PC,
  seamlessly opens Microsoft Edge / Chrome in native frameless --app= desktop mode (or default browser)
  so AutoLithoStudio.exe NEVER crashes with an unhandled pythonnet exception!
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Optional, Tuple

# PyInstaller --windowed sets sys.stdout / sys.stderr to None, which causes uvicorn's default
# log formatter (sys.stdout.isatty()) to raise AttributeError and kill the local server thread!
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _unblock_windows_dlls(base_dirs: Optional[list[Path]] = None) -> int:
    """Strip Windows Mark-of-the-Web (:Zone.Identifier NTFS ADS) from bundled DLL/PYD/EXE files.

    When a user downloads the Portable ZIP from GitHub and extracts it with Windows Explorer,
    Windows stamps :Zone.Identifier on every extracted file, causing .NET (clr_loader / pythonnet)
    to refuse loading Python.Runtime.dll with 'Failed to resolve Python.Runtime.Loader.Initialize'.
    Removing :Zone.Identifier requires zero admin rights and takes <5 ms.
    """
    if os.name != "nt":
        return 0
    dirs: list[Path] = []
    if base_dirs is not None:
        dirs.extend(base_dirs)
    else:
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            dirs.append(Path(meipass))
        exe_dir = Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False):
            dirs.append(exe_dir)
            internal = exe_dir / "_internal"
            if internal.exists():
                dirs.append(internal)

    unblocked = 0
    seen: set[Path] = set()
    for d in dirs:
        try:
            rd = d.resolve()
        except Exception:
            continue
        if rd in seen or not rd.exists():
            continue
        seen.add(rd)
        try:
            for fp in rd.rglob("*"):
                if fp.is_file() and fp.suffix.lower() in (".dll", ".pyd", ".exe"):
                    ads = f"{fp}:Zone.Identifier"
                    try:
                        os.remove(ads)
                        unblocked += 1
                    except OSError:
                        pass
        except Exception:
            pass
    return unblocked


# MUST run before importing webview / pythonnet / clr!
_unblock_windows_dlls()

import uvicorn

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


def _save_window_geometry(win: Any) -> None:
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


_SERVER_ERROR: Optional[str] = None


def _run_server(port: int) -> None:
    global _SERVER_ERROR
    try:
        config = uvicorn.Config(
            fastapi_app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)
        server.run()
    except Exception as exc:
        _SERVER_ERROR = f"{type(exc).__name__}: {exc}"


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


def _find_chromium_app_browser() -> Optional[str]:
    """Locate Microsoft Edge or Google Chrome for frameless native --app= window fallback."""
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    for exe in ("msedge", "chrome"):
        found = shutil.which(exe)
        if found:
            return found
    return None


def _run_fallback_control_window(base_url: str, reason: str) -> None:
    """Keep local backend alive cleanly when browser handed off to an existing process."""
    try:
        import tkinter as tk

        root = tk.Tk()
        root.title("AutoLitho Studio — Local Engine Active")
        root.configure(bg="#09090B")
        root.resizable(False, False)
        tk.Label(root, text="AUTOLITHO STUDIO · RUNNING IN BROWSER APP MODE", fg="#E5A00D", bg="#09090B", font=("Segoe UI", 9, "bold")).pack(padx=18, pady=(14, 4), anchor="w")
        tk.Label(root, text=f"Local engine live at {base_url}", fg="#F4F4F5", bg="#09090B", font=("Consolas", 10)).pack(padx=18, pady=(0, 4), anchor="w")
        tk.Label(root, text="Close this small window when you are done using AutoLitho Studio.", fg="#A1A1AA", bg="#09090B", font=("Segoe UI", 9)).pack(padx=18, pady=(0, 12), anchor="w")
        row = tk.Frame(root, bg="#09090B")
        row.pack(fill="x", padx=18, pady=(0, 14))
        tk.Button(row, text="Open AutoLitho", command=lambda: webbrowser.open(base_url), bg="#E5A00D", fg="#09090B", font=("Segoe UI", 9, "bold"), relief="flat", padx=14, pady=5, cursor="hand2").pack(side="left")
        tk.Button(row, text="Quit Server", command=root.destroy, bg="#222228", fg="#F4F4F5", font=("Segoe UI", 9), relief="flat", padx=14, pady=5, cursor="hand2").pack(side="right")
        root.update_idletasks()
        w, h = max(430, root.winfo_reqwidth() + 12), max(145, root.winfo_reqheight() + 8)
        sx, sy = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{w}x{h}+{(sx - w)//2}+{(sy - h)//2}")
        root.mainloop()
    except Exception:
        # Headless fallback: keep server alive until user interrupts
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass


def _launch_native_app_fallback(base_url: str, x: int, y: int, width: int, height: int, maximized: bool, reason: str = "") -> None:
    """Zero-.NET fallback: launch Edge/Chrome in standalone --app= desktop window mode, or default browser."""
    browser = _find_chromium_app_browser()
    if browser:
        profile_dir = DATA_DIR / "edge_app_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            browser,
            f"--app={base_url}",
            f"--user-data-dir={profile_dir}",
            f"--window-size={width},{height}",
            f"--window-position={x},{y}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        if maximized:
            cmd.append("--start-maximized")
        t0 = time.time()
        try:
            proc = subprocess.Popen(cmd)
            proc.wait()
            # If browser handed off immediately to an existing Edge/Chrome instance (< 3s), keep server alive!
            if (time.time() - t0) < 3.0:
                _run_fallback_control_window(base_url, reason)
            return
        except Exception:
            pass

    webbrowser.open(base_url)
    _run_fallback_control_window(base_url, reason)


def main() -> None:
    port = _find_free_port(8088)
    thread = threading.Thread(target=_run_server, args=(port,), daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    if not _wait_for_health(f"{base_url}/api/health", timeout=20.0):
        # Show clear diagnostic instead of an empty browser '127.0.0.1 refused to connect' screen
        err_msg = _SERVER_ERROR or f"Local FastAPI engine did not respond on {base_url}/api/health within 20 s."
        try:
            import tkinter as tk
            from tkinter import messagebox
            r = tk.Tk(); r.withdraw()
            messagebox.showerror("AutoLitho Studio Startup Error", err_msg)
            r.destroy()
        except Exception:
            pass
        return

    x, y, width, height, maximized = _load_window_geometry()
    webview_profile = DATA_DIR / "webview_profile"
    webview_profile.mkdir(parents=True, exist_ok=True)

    # Attempt native PyWebView + Edge WebView2 first; seamlessly fall back to Edge/Chrome --app=
    # mode if pythonnet/.NET/WebView2 fails for ANY reason on the user's Windows machine!
    try:
        import webview  # noqa: WPS433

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
        webview.start(debug=False, private_mode=False, storage_path=str(webview_profile))
    except Exception as exc:
        _launch_native_app_fallback(base_url, x, y, width, height, maximized, reason=str(exc))


if __name__ == "__main__":
    main()
