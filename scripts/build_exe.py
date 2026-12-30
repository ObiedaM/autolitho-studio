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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.server_sync import OPTIONAL_SERVER_FILES, SERVER_CORE_FILES

BUILD_ROOT = Path.home() / "AutoLithoStudio_Build"
DIST_DIR = BUILD_ROOT / "dist"
WORK_DIR = BUILD_ROOT / "build"
SPEC_DIR = BUILD_ROOT / "spec"


def build_pyinstaller_cmd() -> list[str]:
    """Build the PyInstaller CLI command including all SERVER_CORE_FILES needed for frozen server sync."""
    sep = ";" if os.name == "nt" else ":"
    backend_sync_datas: list[str] = []
    seen_rels: set[str] = set()
    for rel_path in (*SERVER_CORE_FILES, *OPTIONAL_SERVER_FILES):
        clean_rel = rel_path.replace("\\", "/").lstrip("/")
        if not clean_rel.startswith("backend/") or clean_rel in seen_rels:
            continue
        seen_rels.add(clean_rel)
        src_file = ROOT / clean_rel
        if src_file.is_file():
            dest_dir = str(Path(clean_rel).parent)
            backend_sync_datas.extend(["--add-data", f"{src_file}{sep}{dest_dir}"])

    return [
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
        *backend_sync_datas,
        "--hidden-import",
        "backend.server_sync",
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


def main() -> None:
    for d in (BUILD_ROOT, DIST_DIR, WORK_DIR, SPEC_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cmd = build_pyinstaller_cmd()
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
