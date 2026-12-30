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


def test_dpi_proof_maximize_persistence() -> None:
    """Verify Windows DPI-proof IsZoomed(hwnd) maximize persistence and ShowWindow(SW_MAXIMIZE) on launch."""
    import ctypes
    import json
    from unittest.mock import patch
    import desktop_app

    class _FakeHandle:
        def ToInt64(self) -> int:
            return 0x123456

    class _FakeNative:
        Handle = _FakeHandle()

    class _FakeWin:
        title = "AutoLitho Studio"
        native = _FakeNative()
        # 150% DPI logical size on 1920x1080 monitor (logical 1280x680 vs physical 1920x1020)
        x = -8
        y = -8
        width = 1280
        height = 680
        maximized = False

        def __init__(self) -> None:
            self.maximize_called = False

        def maximize(self) -> None:
            self.maximize_called = True

    with tempfile.TemporaryDirectory() as td:
        orig_state_file = desktop_app.WINDOW_STATE_FILE
        orig_normal = desktop_app._LAST_NORMAL_BOUNDS
        try:
            desktop_app.WINDOW_STATE_FILE = Path(td) / "window_state.json"
            desktop_app._LAST_NORMAL_BOUNDS = None
            # Pre-seed normal restored bounds
            desktop_app.WINDOW_STATE_FILE.write_text(
                json.dumps({"x": 120, "y": 80, "width": 1100, "height": 700, "maximized": False}),
                encoding="utf-8",
            )
            fake = _FakeWin()
            if os.name == "nt":
                with (
                    patch.object(desktop_app, "_get_windows_work_area", return_value=(0, 0, 1920, 1020)),
                    patch.object(ctypes.windll.user32, "IsZoomed", return_value=1),
                    patch.object(ctypes.windll.user32, "IsIconic", return_value=0),
                ):
                    desktop_app._save_window_geometry(fake)
                saved = json.loads(desktop_app.WINDOW_STATE_FILE.read_text(encoding="utf-8"))
                assert saved["maximized"] is True, f"DPI-scaled maximized window saved maximized=False: {saved}"
                assert saved["width"] == 1100 and saved["height"] == 700, f"Restored bounds clobbered: {saved}"
                assert saved["x"] == 120 and saved["y"] == 80, f"Restored position clobbered: {saved}"

                # Minimized (IsIconic=1) MUST NOT overwrite saved state!
                fake.width, fake.height = 160, 28
                with (
                    patch.object(ctypes.windll.user32, "IsIconic", return_value=1),
                    patch.object(ctypes.windll.user32, "IsZoomed", return_value=0),
                ):
                    desktop_app._save_window_geometry(fake)
                saved2 = json.loads(desktop_app.WINDOW_STATE_FILE.read_text(encoding="utf-8"))
                assert saved2["maximized"] is True and saved2["width"] == 1100

                # _ensure_maximized_on_shown must call ShowWindow(hwnd, SW_MAXIMIZE=3) if not zoomed yet
                show_calls: list[tuple[int, int]] = []
                def _fake_show(hwnd_arg, cmd_arg):
                    show_calls.append((int(getattr(hwnd_arg, "value", hwnd_arg)), int(cmd_arg)))
                    return 1
                with (
                    patch.object(ctypes.windll.user32, "IsZoomed", side_effect=[0, 1]),
                    patch.object(ctypes.windll.user32, "ShowWindow", side_effect=_fake_show),
                ):
                    desktop_app._ensure_maximized_on_shown(fake)
                assert show_calls and show_calls[0][1] == desktop_app.SW_MAXIMIZE
        finally:
            desktop_app.WINDOW_STATE_FILE = orig_state_file
            desktop_app._LAST_NORMAL_BOUNDS = orig_normal
    print("[PASS] 4. DPI-proof IsZoomed(hwnd) maximize persistence & ShowWindow(SW_MAXIMIZE) verified")


def test_instant_startup_and_frontend_hardening() -> None:
    """Verify zero broken-image icons on cold start, parallel non-blocking preview, escHtml XSS guard & v6.6.0 UI."""
    html_src = (REPO / "frontend" / "index.html").read_text(encoding="utf-8")
    js_src = (REPO / "frontend" / "app.js").read_text(encoding="utf-8")

    assert 'class="wm-ver' in html_src and '>6.6.0</' in html_src, "Stale version badge in frontend/index.html"
    assert 'id="btnUpdateAvailable"' in html_src and 'id="btnVerCheck"' in html_src, "Missing topbar update checker controls"
    for img_id in ("imgTarget", "imgMask", "imgWafer", "imgError"):
        m = re.search(rf'<img[^>]*id="{img_id}"[^>]*>', html_src)
        assert m is not None, f"Missing #{img_id} in frontend/index.html"
        tag = m.group(0)
        assert 'src="data:image/' in tag, f"#{img_id} missing data-URI placeholder (causes broken-image icon!): {tag}"
        assert 'src=""' not in tag

    assert "const escHtml =" in js_src, "Missing escHtml XSS sanitizer in frontend/app.js"
    assert 'const PREFS_KEY = "autolitho_prefs_v66";' in js_src
    # Verify init() starts runManualSim in parallel BEFORE awaiting probeServer
    init_block = js_src.split("async function init()", 1)[1].split("init();", 1)[0]
    sim_pos = init_block.find("runManualSim({}, true, true)")
    probe_pos = init_block.find("probeServer()")
    assert sim_pos != -1 and probe_pos != -1 and sim_pos < probe_pos, "init() must kick off instant local preview before probeServer()"
    assert "await probeServer()" not in init_block, "init() must NOT block on await probeServer()"
    print("[PASS] 5. Instant startup (zero broken-image icons, parallel preview) & frontend v6.6.0 checks passed")


def test_installer_safe_target_and_version() -> None:
    """Verify installer v6.6.0 parity, frozen server_sync bundle coverage, env-var shortcut escaping, and safe-dir guard."""
    src = (REPO / "scripts" / "build_installer.py").read_text(encoding="utf-8")
    assert 'VERSION = "6.6.0"' in src
    assert 'APP_VERSION = "6.6.0"' in src
    assert "$env:AL_LNK_PATH" in src, "_create_shortcut must use env vars instead of inline PS quoting"

    # Verify scripts/build_exe.py bundles ALL SERVER_CORE_FILES & backend.server_sync for frozen .exe server sync
    from backend.server_sync import SERVER_CORE_FILES
    from scripts import build_exe
    pyi_cmd = build_exe.build_pyinstaller_cmd()
    assert "backend.server_sync" in pyi_cmd, "build_exe.py missing --hidden-import backend.server_sync"
    add_datas = [pyi_cmd[i + 1] for i in range(len(pyi_cmd) - 1) if pyi_cmd[i] == "--add-data"]
    for rel in SERVER_CORE_FILES:
        if rel.startswith("server_worker/"):
            assert any("server_worker" in d for d in add_datas), f"Missing server_worker data for {rel}"
        else:
            norm_rel = rel.replace("/", os.sep)
            assert any(norm_rel in d for d in add_datas), f"Missing frozen --add-data source for {rel}"

    tree = ast.parse(src)
    wizard_code = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "INSTALLER_GUI_CODE":
                    wizard_code = ast.literal_eval(node.value)
    assert wizard_code
    ns: dict = {"__name__": "setup_safe_test"}
    exec(compile(wizard_code, "setup_safe_test.py", "exec"), ns)
    safe_fn = ns["_safe_install_target"]

    # Non-empty unrelated folder must NOT be wiped directly — must redirect to <dir>/AutoLithoStudio
    with tempfile.TemporaryDirectory() as td:
        unrelated = Path(td) / "MyDocs"
        unrelated.mkdir()
        (unrelated / "important.txt").write_text("keep me", encoding="utf-8")
        chosen = safe_fn(unrelated)
        assert chosen == (unrelated / "AutoLithoStudio").resolve(), f"Expected safe subdir redirect, got {chosen}"

        # Existing AutoLithoStudio folder with AutoLithoStudio.exe updates in-place
        existing_app = Path(td) / "AutoLithoStudio"
        existing_app.mkdir()
        (existing_app / "AutoLithoStudio.exe").write_bytes(b"MZ")
        assert safe_fn(existing_app) == existing_app.resolve()

    # Protected Home / Documents redirects safely
    assert safe_fn(Path.home()) == (Path.home() / "AutoLithoStudio").resolve()
    print("[PASS] 6. Installer v6.6.0 version, frozen server_sync bundle, env-var PowerShell safety & safe-dir guard verified")


if __name__ == "__main__":
    test_setup_wizard_gui_instantiation()
    test_zone_identifier_unblocking_and_fallback()
    test_windowed_none_stdout_uvicorn_config()
    test_dpi_proof_maximize_persistence()
    test_instant_startup_and_frontend_hardening()
    test_installer_safe_target_and_version()
    print("\nALL PACKAGING & WINDOWS DISTRIBUTION TESTS PASSED!")
