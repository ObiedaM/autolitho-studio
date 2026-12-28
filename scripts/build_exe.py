r"""Build a standalone Windows desktop executable (AutoLithoStudio.exe) using PyInstaller.

Usage:
    %USERPROFILE%\.autolitho_venv\Scripts\python.exe build_exe.py

Outputs a portable Windows app folder to:
    %USERPROFILE%\AutoLithoStudio_Build\dist\AutoLithoStudio\AutoLithoStudio.exe
(built on local SSD so Google Drive never gets flooded with thousands of build artifacts!)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_ROOT = Path.home() / "AutoLithoStudio_Build"
DIST_DIR = BUILD_ROOT / "dist"
WORK_DIR = BUILD_ROOT / "build"
SPEC_DIR = BUILD_ROOT / "spec"


def main() -> None:
    for d in (BUILD_ROOT, DIST_DIR, WORK_DIR, SPEC_DIR):
        d.mkdir(parents=True, exist_ok=True)

    sep = ";" if os.name == "nt" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name",
        "AutoLithoStudio",
        "--icon",
        str(ROOT / "frontend" / "autolitho.ico"),
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(WORK_DIR),
        "--specpath",
        str(SPEC_DIR),
        "--add-data",
        f"{ROOT / 'frontend'}{sep}frontend",
        "--add-data",
        f"{ROOT / 'server_worker'}{sep}server_worker",
        "--add-data",
        f"{ROOT / 'backend' / 'benchmarks'}{sep}backend{os.sep}benchmarks",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        "--hidden-import",
        "websockets",
        "--hidden-import",
        "paramiko",
        "--hidden-import",
        "multipart",
        "--hidden-import",
        "webview",
        "--hidden-import",
        "httpx",
        str(ROOT / "desktop_app.py"),
    ]
    print("Building standalone AutoLithoStudio.exe on local SSD...")
    print("Output folder:", DIST_DIR / "AutoLithoStudio")
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)
    exe_path = DIST_DIR / "AutoLithoStudio" / "AutoLithoStudio.exe"
    print("\n============================================================")
    print(f"  BUILD SUCCESS: {exe_path}")
    print("  Zip this folder or run scripts/build_installer.py to package the Windows installer.")
    print("============================================================")


if __name__ == "__main__":
    main()
