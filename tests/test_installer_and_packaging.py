"""Automated Packaging, Setup Wizard & Windows Mark-of-the-Web Protection Smoke Tests.

Run anytime with:
    python tests/test_installer_and_packaging.py

Prevents shipping broken Windows installers or Portable ZIPs:
  1. Instantiates the exact SetupWizard Tkinter GUI from scripts/build_installer.py and renders
     every widget (catches invalid float Tcl font sizes like '9.5' immediately!).
  2. Verifies zero non-integer Tkinter font sizes anywhere in scripts/build_installer.py & desktop_app.py.
  3. Writes a real NTFS :Zone.Identifier Mark-of-the-Web stream onto a test .dll and verifies
     desktop_app._unblock_windows_dlls() strips it cleanly (prevents Python.Runtime.dll crashes!).
  4. Verifies desktop_app._find_chromium_app_browser() finds Edge/Chrome for zero-.NET fallback.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def test_setup_wizard_gui_instantiation() -> None:
    src = (REPO / "scripts" / "build_installer.py").read_text(encoding="utf-8")
    # Static check: no float font sizes in font=(..., X.Y)
    bad_fonts = re.findall(r'font\s*=\s*\([^)]*\d+\.\d+[^)]*\)', src)
    assert not bad_fonts, f"Float Tkinter font size detected (causes TclError!): {bad_fonts}"

    # Extract INSTALLER_GUI_CODE and actually instantiate SetupWizard in Tkinter!
    tree = ast.parse(src)
    wizard_code = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "INSTALLER_GUI_CODE":
                    wizard_code = ast.literal_eval(node.value)
    assert wizard_code, "Could not locate INSTALLER_GUI_CODE in scripts/build_installer.py"

    ns: dict = {"__name__": "setup_wizard_test"}
    exec(compile(wizard_code, "setup_wizard_test.py", "exec"), ns)
    wiz = ns["SetupWizard"]()
    try:
        wiz.withdraw()
        wiz.update_idletasks()
        assert wiz.winfo_reqwidth() > 300 and wiz.winfo_reqheight() > 200
    finally:
        wiz.destroy()
    print("[PASS] 1. SetupWizard Tkinter GUI instantiates cleanly with zero TclError")


def test_zone_identifier_unblocking_and_fallback() -> None:
    import desktop_app

    # Static check: no float font sizes in desktop_app.py either
    d_src = (REPO / "desktop_app.py").read_text(encoding="utf-8")
    bad_fonts = re.findall(r'font\s*=\s*\([^)]*\d+\.\d+[^)]*\)', d_src)
    assert not bad_fonts, f"Float Tkinter font size in desktop_app.py: {bad_fonts}"

    if os.name == "nt":
        with tempfile.TemporaryDirectory() as td:
            dll_path = Path(td) / "Python.Runtime.dll"
            dll_path.write_bytes(b"MZ_FAKE_DLL")
            ads = f"{dll_path}:Zone.Identifier"
            with open(ads, "w", encoding="utf-8") as fh:
                fh.write("[ZoneTransfer]\r\nZoneId=3\r\n")
            assert os.path.exists(ads), "Failed to stamp Zone.Identifier test stream"
            removed = desktop_app._unblock_windows_dlls([Path(td)])
            assert removed >= 1, f"Expected >= 1 unblocked DLL, got {removed}"
            assert not os.path.exists(ads), "Zone.Identifier stream still present after unblock!"

    browser = desktop_app._find_chromium_app_browser()
    assert browser is not None, "Expected Edge or Chrome fallback browser on Windows"
    print(f"[PASS] 2. Windows Mark-of-the-Web :Zone.Identifier unblocked + fallback ready ({Path(browser).name})")


def test_windowed_none_stdout_uvicorn_config() -> None:
    """Reproduces PyInstaller --windowed mode where sys.stdout/sys.stderr are None."""
    import desktop_app
    import uvicorn

    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        sys.stdout = None  # type: ignore[assignment]
        sys.stderr = None  # type: ignore[assignment]
        cfg = uvicorn.Config(
            desktop_app.fastapi_app,
            host="127.0.0.1",
            port=18089,
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        cfg.load()
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
    print("[PASS] 3. Windowed (sys.stdout=None) uvicorn config loads with zero isatty() crash")


if __name__ == "__main__":
    test_setup_wizard_gui_instantiation()
    test_zone_identifier_unblocking_and_fallback()
    test_windowed_none_stdout_uvicorn_config()
    print("\nALL PACKAGING & WINDOWS DISTRIBUTION TESTS PASSED!")
