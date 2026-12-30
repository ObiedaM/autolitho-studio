r"""Build BOTH distribution packages for AutoLitho Studio v6.6.0 on local SSD:
  1. AutoLithoStudio_v6.6.0_Windows_Portable.zip  (Zero-install portable archive)
  2. AutoLithoStudio_Setup_v6.6.0.exe             (Native Windows GUI Setup Wizard: installs to
     %LOCALAPPDATA%\\Programs\\AutoLithoStudio, creates Desktop + Start Menu shortcuts with icon,
     registers in Windows Installed Apps with uninstaller, and keeps user files isolated in
     %LOCALAPPDATA%\\AutoLithoStudio!)

Usage:
    %USERPROFILE%\.autolitho_venv\Scripts\python.exe build_installer.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

VERSION = "6.6.0"
ROOT = Path(__file__).resolve().parent.parent
BUILD_ROOT = Path.home() / "AutoLithoStudio_Build"
DIST_APP_DIR = BUILD_ROOT / "dist" / "AutoLithoStudio"
RELEASE_DIR = BUILD_ROOT / "release"
INSTALLER_WORK = BUILD_ROOT / "installer_build"
INSTALLER_SPEC = BUILD_ROOT / "installer_spec"

INSTALLER_GUI_CODE = r'''"""AutoLitho Studio Native Windows Setup Wizard (Cleanroom Obsidian & Safelight Amber)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import winreg
import zipfile
from pathlib import Path

APP_NAME = "AutoLitho Studio"
APP_VERSION = "6.6.0"
PUBLISHER = "Obieda Hassouneh"
UNINSTALL_REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoLithoStudio"


def _payload_zip() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "payload" / "AutoLithoStudio_payload.zip"


def _icon_path() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "payload" / "autolitho.ico"


def _get_desktop_dir() -> Path:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        if out and Path(out).exists():
            return Path(out)
    except Exception:
        pass
    return Path.home() / "Desktop"


def _create_shortcut(lnk_path: Path, target_exe: Path, work_dir: Path, icon_file: Path, desc: str) -> None:
    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["AL_LNK_PATH"] = str(lnk_path)
    env["AL_TARGET_EXE"] = str(target_exe)
    env["AL_WORK_DIR"] = str(work_dir)
    env["AL_ICON_FILE"] = str(icon_file)
    env["AL_DESC"] = str(desc)
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        "$s = $ws.CreateShortcut($env:AL_LNK_PATH); "
        "$s.TargetPath = $env:AL_TARGET_EXE; "
        "$s.WorkingDirectory = $env:AL_WORK_DIR; "
        "$s.IconLocation = $env:AL_ICON_FILE; "
        "$s.Description = $env:AL_DESC; "
        "$s.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        env=env,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _safe_install_target(raw_dir: Path) -> Path:
    """Protect drive roots, user folders, and non-empty unrelated directories from accidental deletion."""
    target = raw_dir.resolve()
    protected = {
        Path.home().resolve(),
        (Path.home() / "Desktop").resolve(),
        (Path.home() / "Documents").resolve(),
        (Path.home() / "Downloads").resolve(),
    }
    for env_k in ("LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMROOT", "USERPROFILE"):
        v = os.environ.get(env_k)
        if v:
            try:
                protected.add(Path(v).resolve())
            except Exception:
                pass
    if target.parent == target or target in protected:
        target = target / "AutoLithoStudio"
    elif target.exists() and any(target.iterdir()) and not (target / "AutoLithoStudio.exe").exists():
        target = target / "AutoLithoStudio"
    return target


def _write_uninstaller(install_dir: Path, desktop_lnk: Path, start_dir: Path) -> Path:
    uninst = install_dir / "uninstall.bat"
    uninst.write_text(
        "@echo off\r\n"
        "echo Uninstalling AutoLitho Studio (your personal masks in %%LOCALAPPDATA%%\\AutoLithoStudio are preserved)...\r\n"
        "taskkill /F /IM AutoLithoStudio.exe >nul 2>&1\r\n"
        "timeout /t 1 /nobreak >nul\r\n"
        f'del /F /Q "{desktop_lnk}" >nul 2>&1\r\n'
        f'rmdir /S /Q "{start_dir}" >nul 2>&1\r\n'
        f'reg delete "HKCU\\{UNINSTALL_REG_KEY}" /f >nul 2>&1\r\n'
        f'start /b "" cmd /c "timeout /t 2 /nobreak >nul & rmdir /S /Q ""{install_dir}"""\r\n'
        "exit /b 0\r\n",
        encoding="utf-8",
    )
    return uninst


def _register_installed_app(install_dir: Path, exe_path: Path, uninst_path: Path) -> None:
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_KEY) as k:
            winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(k, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
            winreg.SetValueEx(k, "Publisher", 0, winreg.REG_SZ, PUBLISHER)
            winreg.SetValueEx(k, "DisplayIcon", 0, winreg.REG_SZ, str(exe_path))
            winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
            winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'cmd /c "{uninst_path}"')
            winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(k, "NoRepair", 0, winreg.REG_DWORD, 1)
    except Exception:
        pass


class SetupWizard(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{APP_NAME} v{APP_VERSION} Setup")
        self.configure(bg="#09090B")
        self.resizable(False, False)

        try:
            ico = _icon_path()
            if ico.exists():
                self.iconbitmap(str(ico))
        except Exception:
            pass

        default_dir = str(Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Programs" / "AutoLithoStudio")
        self.install_dir_var = tk.StringVar(value=default_dir)
        self.desktop_var = tk.BooleanVar(value=True)
        self.startmenu_var = tk.BooleanVar(value=True)
        self.launch_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready to install. No administrator password required.")

        # Header
        hdr = tk.Frame(self, bg="#121216", pady=16, padx=22)
        hdr.pack(fill="x")
        tk.Label(hdr, text="AUTOLITHO STUDIO · SETUP WIZARD", fg="#E5A00D", bg="#121216", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(hdr, text=f"Install {APP_NAME} v{APP_VERSION}", fg="#F4F4F5", bg="#121216", font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(2, 0))
        tk.Label(
            hdr,
            text="Computational Lithography Workbench · Offline Abbe-Hopkins + Campus Synopsys S-Litho",
            fg="#A1A1AA", bg="#121216", font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        body = tk.Frame(self, bg="#09090B", padx=22, pady=16)
        body.pack(fill="both", expand=True)

        tk.Label(body, text="Installation Folder (user masks & projects stay safely isolated in AppData):", fg="#D4D4D8", bg="#09090B", font=("Segoe UI", 9)).pack(anchor="w")
        row = tk.Frame(body, bg="#09090B")
        row.pack(fill="x", pady=(6, 12))
        tk.Entry(row, textvariable=self.install_dir_var, bg="#121216", fg="#F4F4F5", insertbackground="#E5A00D", relief="flat", font=("Consolas", 10)).pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
        tk.Button(row, text="Browse…", command=self._browse, bg="#222228", fg="#F4F4F5", relief="flat", padx=12, pady=4, cursor="hand2").pack(side="right")

        for text, var in [
            ("Create Desktop shortcut", self.desktop_var),
            ("Create Start Menu shortcut & Windows Apps entry", self.startmenu_var),
            ("Launch AutoLitho Studio after installation", self.launch_var),
        ]:
            tk.Checkbutton(
                body, text=text, variable=var,
                bg="#09090B", fg="#E4E4E7", selectcolor="#18181B",
                activebackground="#09090B", activeforeground="#F4F4F5", font=("Segoe UI", 10),
            ).pack(anchor="w", pady=2)

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Amber.Horizontal.TProgressbar", troughcolor="#18181B", background="#E5A00D", thickness=10)
        self.prog = ttk.Progressbar(body, style="Amber.Horizontal.TProgressbar", maximum=100, value=0)
        self.prog.pack(fill="x", pady=(16, 6))

        tk.Label(body, textvariable=self.status_var, fg="#A1A1AA", bg="#09090B", font=("Consolas", 9)).pack(anchor="w")

        foot = tk.Frame(self, bg="#121216", padx=22, pady=12)
        foot.pack(fill="x", side="bottom")
        self.btn_cancel = tk.Button(foot, text="Cancel", command=self.destroy, bg="#222228", fg="#D4D4D8", relief="flat", padx=16, pady=6, cursor="hand2")
        self.btn_cancel.pack(side="right", padx=(8, 0))
        self.btn_install = tk.Button(foot, text="Install Now", command=self._start_install, bg="#E5A00D", fg="#09090B", font=("Segoe UI", 10, "bold"), relief="flat", padx=22, pady=6, cursor="hand2")
        self.btn_install.pack(side="right")

        # Auto-fit and center cleanly on screen (works cleanly on 100%, 125%, and 150% Windows DPI)
        self.update_idletasks()
        w = max(560, self.winfo_reqwidth() + 12)
        h = max(405, self.winfo_reqheight() + 12)
        sx, sy = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sx - w)//2}+{(sy - h)//2}")

    def _browse(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.install_dir_var.get())
        if chosen:
            self.install_dir_var.set(str(Path(chosen) / "AutoLithoStudio"))

    def _start_install(self) -> None:
        self.btn_install.config(state="disabled")
        self.btn_cancel.config(state="disabled")
        threading.Thread(target=self._do_install, daemon=True).start()

    def _set_ui(self, pct: float, msg: str) -> None:
        self.after(0, lambda: (self.prog.config(value=pct), self.status_var.set(msg)))

    def _do_install(self) -> None:
        try:
            install_dir = _safe_install_target(Path(self.install_dir_var.get()))
            self._set_ui(5, "Closing any running AutoLitho Studio instance…")
            subprocess.run(["taskkill", "/F", "/IM", "AutoLithoStudio.exe"], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

            if install_dir.exists() and (install_dir / "AutoLithoStudio.exe").exists():
                self._set_ui(12, "Cleaning previous application files (user data untouched)…")
                shutil.rmtree(install_dir, ignore_errors=True)
            install_dir.mkdir(parents=True, exist_ok=True)

            zpath = _payload_zip()
            with zipfile.ZipFile(zpath, "r") as zf:
                members = zf.infolist()
                total = max(len(members), 1)
                for idx, m in enumerate(members, 1):
                    zf.extract(m, install_dir)
                    if idx % 20 == 0 or idx == total:
                        pct = 15.0 + 75.0 * (idx / total)
                        self._set_ui(pct, f"Extracting application files ({idx}/{total})…")

            # Proactively strip Windows Mark-of-the-Web (Zone.Identifier) from extracted binaries/DLLs
            # so .NET / pythonnet / WebView2 never fail with "Failed to resolve Python.Runtime.Loader.Initialize"
            for fp in install_dir.rglob("*"):
                if fp.is_file() and fp.suffix.lower() in (".dll", ".pyd", ".exe"):
                    try:
                        os.remove(f"{fp}:Zone.Identifier")
                    except OSError:
                        pass

            exe_path = install_dir / "AutoLithoStudio.exe"
            ico_dst = install_dir / "_internal" / "frontend" / "autolitho.ico"
            if not ico_dst.exists():
                ico_dst = exe_path

            desktop_lnk = _get_desktop_dir() / f"{APP_NAME}.lnk"
            start_dir = Path(os.environ.get("APPDATA", str(Path.home()))) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / APP_NAME
            start_lnk = start_dir / f"{APP_NAME}.lnk"

            self._set_ui(93, "Creating Windows shortcuts & uninstaller…")
            if self.desktop_var.get():
                _create_shortcut(desktop_lnk, exe_path, install_dir, ico_dst, "AutoLitho Studio — Computational Lithography Workbench")
            if self.startmenu_var.get():
                _create_shortcut(start_lnk, exe_path, install_dir, ico_dst, "AutoLitho Studio — Computational Lithography Workbench")
                uninst = _write_uninstaller(install_dir, desktop_lnk, start_dir)
                _register_installed_app(install_dir, exe_path, uninst)

            self._set_ui(100, f"Installed cleanly to {install_dir}")
            if self.launch_var.get() and exe_path.exists():
                subprocess.Popen([str(exe_path)], cwd=str(install_dir))
            self.after(200, lambda: (messagebox.showinfo("Installation Complete", f"{APP_NAME} v{APP_VERSION} has been installed cleanly!\n\nLocation: {install_dir}\nYour personal masks & projects are stored safely in %LOCALAPPDATA%\\AutoLithoStudio."), self.destroy()))
        except Exception as exc:
            self.after(0, lambda: (messagebox.showerror("Installation Error", str(exc)), self.btn_install.config(state="normal"), self.btn_cancel.config(state="normal")))


if __name__ == "__main__":
    SetupWizard().mainloop()
'''


def main() -> None:
    if not (DIST_APP_DIR / "AutoLithoStudio.exe").exists():
        print("ERROR: Build AutoLithoStudio.exe first via build_exe.py")
        sys.exit(1)

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    INSTALLER_WORK.mkdir(parents=True, exist_ok=True)
    INSTALLER_SPEC.mkdir(parents=True, exist_ok=True)

    # 1. Create Portable ZIP (also used as installer payload!)
    portable_zip = RELEASE_DIR / f"AutoLithoStudio_v{VERSION}_Windows_Portable.zip"
    print(f"[1/2] Packaging Portable ZIP -> {portable_zip} ...")
    with zipfile.ZipFile(portable_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(DIST_APP_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(DIST_APP_DIR)))
    zip_mb = portable_zip.stat().st_size / (1024 * 1024)
    print(f"      Portable ZIP ready: {zip_mb:.1f} MB")

    # 2. Build Standalone Windows GUI Setup Wizard (.exe)
    payload_dir = INSTALLER_WORK / "payload"
    payload_dir.mkdir(parents=True, exist_ok=True)
    payload_copy = payload_dir / "AutoLithoStudio_payload.zip"
    if payload_copy.exists():
        payload_copy.unlink()
    import shutil
    shutil.copy2(portable_zip, payload_copy)
    shutil.copy2(ROOT / "frontend" / "autolitho.ico", payload_dir / "autolitho.ico")

    wizard_py = INSTALLER_WORK / "setup_wizard.py"
    wizard_py.write_text(INSTALLER_GUI_CODE, encoding="utf-8")

    sep = ";" if os.name == "nt" else ":"
    setup_name = f"AutoLithoStudio_Setup_v{VERSION}"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--name",
        setup_name,
        "--icon",
        str(ROOT / "frontend" / "autolitho.ico"),
        "--distpath",
        str(RELEASE_DIR),
        "--workpath",
        str(INSTALLER_WORK / "pyi"),
        "--specpath",
        str(INSTALLER_SPEC),
        "--add-data",
        f"{payload_dir}{sep}payload",
        str(wizard_py),
    ]
    print(f"[2/2] Building Standalone Windows Setup Installer -> {RELEASE_DIR / (setup_name + '.exe')} ...")
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(rc)

    setup_exe = RELEASE_DIR / f"{setup_name}.exe"
    exe_mb = setup_exe.stat().st_size / (1024 * 1024)
    print("\n============================================================")
    print(f"  WINDOWS INSTALLER: {setup_exe} ({exe_mb:.1f} MB)")
    print(f"  PORTABLE ZIP:      {portable_zip} ({zip_mb:.1f} MB)")
    print("  Ready to upload directly to GitHub Releases!")
    print("============================================================")


if __name__ == "__main__":
    main()
