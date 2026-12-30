"""Single-Source-of-Truth Campus Linux Server Sync, SHA-256 Manifest, Runtime Probe & Notification Validator.

Shared by BOTH:
  - FastAPI Cockpit (`backend/app.py` -> `/api/server/sync-status`, `/api/server/sync`, auto-sync on connect/launch)
  - Standalone CLI Deploy Tool (`scripts/deploy_server.py` -> `--stage`, `--check`, `--deploy`, `--smoke`, `--pull-all`)

Guarantees:
  - Deterministic LF-normalized SHA-256 bundle hashing across Windows & Linux
  - Delta SFTP upload over ONE reused Paramiko SSH/SFTP connection
  - Automatic detection of Mode A (`full_parity` with numpy+scipy) vs Mode B (`stdlib_fallback`)
  - Strict HTTPS-only / non-SSRF validation & secret redaction for home result notifications
"""

from __future__ import annotations

import ast
import hashlib
import ipaddress
import json
import os
import posixpath
import re
import shlex
import socket
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .live_console import console_bus
except Exception:
    class _NullConsole:
        def emit(self, *args: Any, **kwargs: Any) -> None:
            pass
    console_bus = _NullConsole()  # type: ignore[assignment]


AUTOLITHO_SYNC_VERSION = "6.6.0"
REMOTE_CORE_DIR = "autolitho/core"
REMOTE_WORKER_DIR = "autolitho/worker"
REMOTE_VENV_DIR = "autolitho/venv"
REMOTE_BATCHES_DIR = "autolitho/batches"
REMOTE_BUNDLE_HASH_FILE = "autolitho/core/bundle.sha256"
REMOTE_MANIFEST_FILE = "autolitho/core/manifest.json"
DEFAULT_SLITHO_PYTHON = "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3"

# Canonical ordered set of required files synced to campus Linux server
SERVER_CORE_FILES: Tuple[str, ...] = (
    "backend/__init__.py",
    "backend/live_console.py",
    "backend/metrics.py",
    "backend/gds_writer.py",
    "backend/layouts/__init__.py",
    "backend/layouts/library.py",
    "backend/engines/__init__.py",
    "backend/engines/local_physics.py",
    "backend/engines/slitho_ssh.py",
    "backend/optimizers/__init__.py",
    "backend/optimizers/opc_recipe.py",
    "backend/optimizers/solvers.py",
    "backend/agent/__init__.py",
    "backend/agent/self_improving_agent.py",
    "server_worker/slitho_worker.py",
    "server_worker/batch_daemon.py",
)

OPTIONAL_SERVER_FILES: Tuple[str, ...] = (
    "backend/models.py",
    "server_worker/openilt_runner.py",
)

ALLOWED_NOTIFY_CHANNELS: Tuple[str, ...] = (
    "none",
    "discord_webhook",
    "ntfy",
    "telegram",
    "webhook_json",
    "smtp",
)

_DISCORD_HOSTS = frozenset({
    "discord.com",
    "discordapp.com",
    "ptb.discord.com",
    "canary.discord.com",
})
_SAFE_TOPIC_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
_TELEGRAM_TOKEN_RE = re.compile(r"^\d{5,20}:[A-Za-z0-9_-]{20,100}$")
_TELEGRAM_CHAT_RE = re.compile(r"^(?:-?\d{3,24}|@[A-Za-z0-9_]{3,64})$")
_EMAIL_RE = re.compile(r"^[^@\s\r\n]+@[^@\s\r\n]+\.[^@\s\r\n]+$")


def resolve_repo_root(repo_root: Optional[Path] = None) -> Path:
    """Resolve AutoLitho bundle/repository root (works both in source tree and frozen PyInstaller app)."""
    if repo_root is not None:
        return Path(repo_root).resolve()
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parent.parent


def remote_dest_for_relpath(home_dir: str, rel_path: str) -> str:
    """Map a repo-relative POSIX path to its canonical remote destination under $HOME/autolitho/."""
    clean_rel = rel_path.replace("\\", "/").lstrip("/")
    home_clean = home_dir.rstrip("/")
    if clean_rel.startswith("server_worker/"):
        return posixpath.join(home_clean, REMOTE_WORKER_DIR, posixpath.basename(clean_rel))
    return posixpath.join(home_clean, REMOTE_CORE_DIR, clean_rel)


def _normalize_lf_bytes(file_path: Path) -> bytes:
    """Read UTF-8 source and normalize CRLF/CR to LF so Windows and Linux SHA-256 digests match identically."""
    raw = file_path.read_text(encoding="utf-8")
    return raw.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def compute_bundle_manifest(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Compute deterministic LF-normalized SHA-256 manifest for SERVER_CORE_FILES (+ present optional files)."""
    root = resolve_repo_root(repo_root)
    files_map: Dict[str, str] = {}
    missing_files: List[str] = []

    for rel in SERVER_CORE_FILES:
        fp = root / Path(rel)
        if not fp.is_file():
            missing_files.append(rel)
            continue
        digest = hashlib.sha256(_normalize_lf_bytes(fp)).hexdigest()
        files_map[rel] = digest

    for rel in OPTIONAL_SERVER_FILES:
        fp = root / Path(rel)
        if fp.is_file():
            digest = hashlib.sha256(_normalize_lf_bytes(fp)).hexdigest()
            files_map[rel] = digest

    h = hashlib.sha256()
    h.update(f"autolitho-server-bundle:{AUTOLITHO_SYNC_VERSION}\n".encode("utf-8"))
    for rel in sorted(files_map.keys()):
        h.update(f"{rel}:{files_map[rel]}\n".encode("utf-8"))
    bundle_hash = h.hexdigest()

    return {
        "version": AUTOLITHO_SYNC_VERSION,
        "bundle_hash": bundle_hash,
        "bundle_hash8": bundle_hash[:8],
        "file_count": len(files_map),
        "files": files_map,
        "missing_files": missing_files,
    }


def verify_local_bundle_syntax(repo_root: Optional[Path] = None) -> Tuple[bool, List[str]]:
    """Parse every Python file in SERVER_CORE_FILES (+ optional present files) via ast.parse (offline check)."""
    root = resolve_repo_root(repo_root)
    errors: List[str] = []
    manifest = compute_bundle_manifest(root)
    for rel in manifest["missing_files"]:
        errors.append(f"Missing required core file: {rel}")
    for rel in sorted(manifest["files"].keys()):
        if not rel.endswith(".py"):
            continue
        fp = root / Path(rel)
        try:
            src = fp.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
        except Exception as exc:
            errors.append(f"Syntax error in {rel}: {exc}")
    return (len(errors) == 0), errors


# -------------------- Remote SSH / SFTP Helpers --------------------

def _exec_on_client(
    client: Any,
    command: str,
    stdin_data: Optional[str] = None,
    timeout: float = 20.0,
) -> Tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    if stdin_data is not None:
        stdin.write(stdin_data)
        stdin.flush()
        stdin.channel.shutdown_write()
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def _remote_python_cmd(slitho_python: str) -> str:
    sl_q = shlex.quote(slitho_python or DEFAULT_SLITHO_PYTHON)
    return (
        "if [ -x /usr/bin/python3 ]; then /usr/bin/python3 -; "
        "elif command -v python3 >/dev/null 2>&1; then python3 -; "
        f"else {sl_q} -; fi"
    )


def _probe_remote_runtime_on_client(
    client: Any,
    slitho_python: str,
    expected_relpaths: List[str],
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Run a single lightweight remote Python probe returning $HOME, bundle hash, live file hashes & numpy/scipy status."""
    probe_cfg = json.dumps({
        "slitho_python": slitho_python or DEFAULT_SLITHO_PYTHON,
        "expected_relpaths": expected_relpaths,
    })
    script = f"""
import hashlib, json, os, posixpath, shutil, socket, subprocess

cfg = json.loads({probe_cfg!r})
home = os.path.expanduser("~").rstrip("/")
sl_py = cfg["slitho_python"]
core_dir = posixpath.join(home, "autolitho", "core")
worker_dir = posixpath.join(home, "autolitho", "worker")
venv_py = posixpath.join(home, "autolitho", "venv", "bin", "python")

hash_file = posixpath.join(core_dir, "bundle.sha256")
manifest_file = posixpath.join(core_dir, "manifest.json")

remote_hash = ""
if os.path.isfile(hash_file):
    try:
        remote_hash = open(hash_file, "r", encoding="utf-8").read().strip().split()[0]
    except Exception:
        remote_hash = ""

remote_manifest = {{}}
if os.path.isfile(manifest_file):
    try:
        remote_manifest = json.load(open(manifest_file, "r", encoding="utf-8"))
    except Exception:
        remote_manifest = {{}}

actual_files = {{}}
for rel in cfg["expected_relpaths"]:
    if rel.startswith("server_worker/"):
        rp = posixpath.join(worker_dir, posixpath.basename(rel))
    else:
        rp = posixpath.join(core_dir, rel)
    if os.path.isfile(rp):
        try:
            raw = open(rp, "r", encoding="utf-8", errors="replace").read().replace("\\r\\n", "\\n").replace("\\r", "\\n")
            actual_files[rel] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        except Exception:
            actual_files[rel] = "ERROR"
    else:
        actual_files[rel] = ""

slitho_ok = bool(os.path.isfile(sl_py) and os.access(sl_py, os.X_OK))

# Check Python interpreters in priority order for Mode A Full Parity (numpy + scipy)
cand_pys = []
for p in (venv_py, sl_py, "/usr/bin/python3", shutil.which("python3") or ""):
    if p and p not in cand_pys and os.path.isfile(p) and os.access(p, os.X_OK):
        cand_pys.append(p)

has_numpy = False
has_scipy = False
has_pil = False
parity_py = ""
py_probes = []
for py in cand_pys:
    try:
        p = subprocess.run(
            [py, "-c",
             "import json\\n"
             "def chk(m):\\n"
             "  try: __import__(m); return True\\n"
             "  except Exception: return False\\n"
             "print(json.dumps({{'numpy': chk('numpy'), 'scipy': chk('scipy'), 'pil': chk('PIL')}}))"],
            capture_output=True, text=True, timeout=6,
        )
        if p.returncode == 0 and p.stdout.strip():
            info = json.loads(p.stdout.strip().splitlines()[-1])
            info["python"] = py
            py_probes.append(info)
            if info.get("numpy") and info.get("scipy") and not parity_py:
                parity_py = py
                has_numpy = True
                has_scipy = True
                has_pil = bool(info.get("pil"))
            elif not parity_py:
                has_numpy = has_numpy or bool(info.get("numpy"))
                has_scipy = has_scipy or bool(info.get("scipy"))
                has_pil = has_pil or bool(info.get("pil"))
    except Exception:
        continue

print(json.dumps({{
    "home": home,
    "host": socket.gethostname(),
    "remote_hash": remote_hash,
    "remote_manifest_version": remote_manifest.get("version", ""),
    "actual_files": actual_files,
    "slitho_ok": slitho_ok,
    "worker_exists": os.path.isfile(posixpath.join(worker_dir, "slitho_worker.py")),
    "daemon_exists": os.path.isfile(posixpath.join(worker_dir, "batch_daemon.py")),
    "core_exists": os.path.isdir(core_dir),
    "has_numpy": has_numpy,
    "has_scipy": has_scipy,
    "has_pil": has_pil,
    "parity_python": parity_py,
    "remote_python_mode": "full_parity" if (has_numpy and has_scipy and parity_py) else "stdlib_fallback",
    "py_probes": py_probes,
}}))
"""
    rc, out, err = _exec_on_client(client, _remote_python_cmd(slitho_python), stdin_data=script, timeout=timeout)
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                return json.loads(ln)
            except Exception:
                continue
    raise RuntimeError(f"Remote sync probe failed (rc={rc}): {(err or out)[-300:]}")


def check_remote_sync_status(
    ssh_manager: Any,
    timeout: float = 12.0,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare local SHA-256 server bundle against campus Linux server & probe Python parity mode."""
    manifest = compute_bundle_manifest(repo_root)
    local_hash = manifest["bundle_hash"]
    local_files: Dict[str, str] = manifest["files"]
    prof = getattr(ssh_manager, "profile", None)
    slitho_py = getattr(prof, "slitho_python", DEFAULT_SLITHO_PYTHON) if prof else DEFAULT_SLITHO_PYTHON
    host_name = getattr(prof, "host", "") if prof else ""

    try:
        client = ssh_manager._open_client(timeout=timeout)
        try:
            probe = _probe_remote_runtime_on_client(
                client,
                slitho_python=slitho_py,
                expected_relpaths=sorted(local_files.keys()),
                timeout=timeout,
            )
        finally:
            client.close()

        actual_files: Dict[str, str] = probe.get("actual_files") or {}
        changed_files = [
            rel for rel in sorted(local_files.keys())
            if actual_files.get(rel, "") != local_files[rel]
        ]
        remote_hash = str(probe.get("remote_hash") or "")
        synced = bool(remote_hash == local_hash and len(changed_files) == 0 and not manifest["missing_files"])

        return {
            "ok": True,
            "connected": True,
            "synced": synced,
            "version": AUTOLITHO_SYNC_VERSION,
            "local_hash": local_hash,
            "local_hash8": local_hash[:8],
            "remote_hash": remote_hash,
            "remote_hash8": remote_hash[:8] if remote_hash else "",
            "changed_files": changed_files,
            "file_count": len(local_files),
            "remote_python_mode": str(probe.get("remote_python_mode") or "stdlib_fallback"),
            "remote_parity_python": str(probe.get("parity_python") or ""),
            "has_numpy": bool(probe.get("has_numpy", False)),
            "has_scipy": bool(probe.get("has_scipy", False)),
            "has_pil": bool(probe.get("has_pil", False)),
            "slitho_ok": bool(probe.get("slitho_ok", False)),
            "slitho_python": slitho_py,
            "worker_exists": bool(probe.get("worker_exists", False)),
            "daemon_exists": bool(probe.get("daemon_exists", False)),
            "core_exists": bool(probe.get("core_exists", False)),
            "host": str(probe.get("host") or host_name),
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "connected": False,
            "synced": False,
            "version": AUTOLITHO_SYNC_VERSION,
            "local_hash": local_hash,
            "local_hash8": local_hash[:8],
            "remote_hash": "",
            "remote_hash8": "",
            "changed_files": sorted(local_files.keys()),
            "file_count": len(local_files),
            "remote_python_mode": "unknown",
            "remote_parity_python": "",
            "has_numpy": False,
            "has_scipy": False,
            "has_pil": False,
            "slitho_ok": False,
            "slitho_python": slitho_py,
            "worker_exists": False,
            "daemon_exists": False,
            "core_exists": False,
            "host": host_name,
            "error": str(exc),
        }


def sync_server_core(
    ssh_manager: Any,
    force: bool = False,
    bootstrap_venv: bool = False,
    timeout: float = 20.0,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Delta-sync AutoLitho server core + workers into ~/autolitho/core/ and ~/autolitho/worker/ over ONE SSH/SFTP session."""
    t0 = time.time()
    root = resolve_repo_root(repo_root)
    manifest = compute_bundle_manifest(root)
    if manifest["missing_files"]:
        raise FileNotFoundError(f"Missing required local core files: {', '.join(manifest['missing_files'])}")

    local_hash = manifest["bundle_hash"]
    local_files: Dict[str, str] = manifest["files"]
    prof = getattr(ssh_manager, "profile", None)
    slitho_py = getattr(prof, "slitho_python", DEFAULT_SLITHO_PYTHON) if prof else DEFAULT_SLITHO_PYTHON
    host_name = getattr(prof, "host", "") if prof else ""

    console_bus.emit(
        "SYNC",
        f"Syncing AutoLitho v{AUTOLITHO_SYNC_VERSION} ({local_hash[:8]}) to {host_name or 'remote server'} (force={force}, bootstrap_venv={bootstrap_venv})...",
    )

    client = ssh_manager._open_client(timeout=timeout)
    try:
        probe_before = _probe_remote_runtime_on_client(
            client,
            slitho_python=slitho_py,
            expected_relpaths=sorted(local_files.keys()),
            timeout=timeout,
        )
        home_dir = str(probe_before.get("home") or "").rstrip("/")
        if not home_dir:
            raise RuntimeError("Could not resolve remote $HOME directory.")

        actual_before: Dict[str, str] = probe_before.get("actual_files") or {}
        if force:
            to_upload = sorted(local_files.keys())
        else:
            to_upload = [
                rel for rel in sorted(local_files.keys())
                if actual_before.get(rel, "") != local_files[rel]
            ]
        skipped = [rel for rel in sorted(local_files.keys()) if rel not in to_upload]

        # Ensure all target directories exist in one command
        dir_set = {
            posixpath.join(home_dir, REMOTE_CORE_DIR),
            posixpath.join(home_dir, REMOTE_WORKER_DIR),
            posixpath.join(home_dir, REMOTE_BATCHES_DIR),
            posixpath.join(home_dir, "autolitho", "jobs"),
            posixpath.join(home_dir, "autolitho", "results"),
        }
        for rel in local_files.keys():
            dir_set.add(posixpath.dirname(remote_dest_for_relpath(home_dir, rel)))
        mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in sorted(dir_set))
        rc_mk, _, err_mk = _exec_on_client(client, mkdir_cmd, timeout=timeout)
        if rc_mk != 0:
            raise RuntimeError(f"Failed to create remote directories: {err_mk.strip()}")

        # Upload ONLY changed files (or all if force=True) + manifest/bundle hash over ONE SFTP session
        sftp = client.open_sftp()
        try:
            for rel in to_upload:
                local_fp = root / Path(rel)
                lf_bytes = _normalize_lf_bytes(local_fp)
                r_dest = remote_dest_for_relpath(home_dir, rel)
                r_tmp = r_dest + ".tmp"
                with sftp.open(r_tmp, "wb") as rf:
                    rf.write(lf_bytes)
                try:
                    sftp.posix_rename(r_tmp, r_dest)
                except Exception:
                    try:
                        sftp.remove(r_dest)
                    except Exception:
                        pass
                    sftp.rename(r_tmp, r_dest)
                if rel.startswith("server_worker/"):
                    try:
                        sftp.chmod(r_dest, 0o755)
                    except Exception:
                        pass

            # Write manifest.json & bundle.sha256 atomically whenever files changed, hash mismatched, or force=True
            need_manifest_write = force or bool(to_upload) or (str(probe_before.get("remote_hash") or "") != local_hash)
            if need_manifest_write:
                manifest_dest = posixpath.join(home_dir, REMOTE_MANIFEST_FILE)
                hash_dest = posixpath.join(home_dir, REMOTE_BUNDLE_HASH_FILE)
                manifest_bytes = json.dumps(
                    {
                        "version": AUTOLITHO_SYNC_VERSION,
                        "bundle_hash": local_hash,
                        "synced_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                        "files": local_files,
                    },
                    indent=2,
                ).encode("utf-8")
                with sftp.open(manifest_dest + ".tmp", "wb") as mf:
                    mf.write(manifest_bytes)
                try:
                    sftp.posix_rename(manifest_dest + ".tmp", manifest_dest)
                except Exception:
                    try:
                        sftp.remove(manifest_dest)
                    except Exception:
                        pass
                    sftp.rename(manifest_dest + ".tmp", manifest_dest)

                with sftp.open(hash_dest + ".tmp", "wb") as hf:
                    hf.write((local_hash + "\n").encode("utf-8"))
                try:
                    sftp.posix_rename(hash_dest + ".tmp", hash_dest)
                except Exception:
                    try:
                        sftp.remove(hash_dest)
                    except Exception:
                        pass
                    sftp.rename(hash_dest + ".tmp", hash_dest)
        finally:
            sftp.close()

        # Compile-check uploaded worker & daemon scripts
        worker_py_q = shlex.quote(posixpath.join(home_dir, REMOTE_WORKER_DIR, "slitho_worker.py"))
        daemon_py_q = shlex.quote(posixpath.join(home_dir, REMOTE_WORKER_DIR, "batch_daemon.py"))
        sl_q = shlex.quote(slitho_py)
        comp_cmd = (
            f"PY_CHK=$( [ -x /usr/bin/python3 ] && echo /usr/bin/python3 || echo {sl_q} ); "
            f"$PY_CHK -m py_compile {worker_py_q} {daemon_py_q} && echo COMPILE_OK"
        )
        rc_c, out_c, err_c = _exec_on_client(client, comp_cmd, timeout=15.0)
        compile_ok = (rc_c == 0) and ("COMPILE_OK" in out_c)

        # Optional user-space Linux venv bootstrap (installs numpy, scipy, pillow if missing)
        venv_bootstrapped = False
        venv_note = ""
        if bootstrap_venv:
            venv_dir_q = shlex.quote(posixpath.join(home_dir, REMOTE_VENV_DIR))
            boot_cmd = (
                "PY_SYS=$( [ -x /usr/bin/python3 ] && echo /usr/bin/python3 || command -v python3 ); "
                f"if [ -z \"$PY_SYS\" ]; then echo NO_SYS_PY; exit 2; fi; "
                f"if [ ! -x {venv_dir_q}/bin/python ]; then $PY_SYS -m venv {venv_dir_q} || exit 3; fi; "
                f"{venv_dir_q}/bin/python -m pip install --upgrade --quiet pip >/dev/null 2>&1 || true; "
                f"{venv_dir_q}/bin/python -m pip install --quiet numpy scipy pillow && echo VENV_OK"
            )
            rc_v, out_v, err_v = _exec_on_client(client, boot_cmd, timeout=180.0)
            if rc_v == 0 and "VENV_OK" in out_v:
                venv_bootstrapped = True
                venv_note = "Created ~/autolitho/venv with numpy, scipy, pillow (Full Desktop Parity enabled)."
            else:
                venv_note = (
                    "Could not bootstrap ~/autolitho/venv (campus server may be offline/air-gapped from PyPI; "
                    f"pure-stdlib Mode B fallback remains fully operational): {(err_v or out_v).strip()[-200:]}"
                )

        # Final post-sync runtime probe
        probe_after = _probe_remote_runtime_on_client(
            client,
            slitho_python=slitho_py,
            expected_relpaths=sorted(local_files.keys()),
            timeout=timeout,
        )
        actual_after = probe_after.get("actual_files") or {}
        remaining_changed = [
            rel for rel in sorted(local_files.keys())
            if actual_after.get(rel, "") != local_files[rel]
        ]
        remote_hash_after = str(probe_after.get("remote_hash") or "")
        synced_ok = bool(remote_hash_after == local_hash and not remaining_changed and compile_ok)

        elapsed = round(time.time() - t0, 2)
        mode_str = str(probe_after.get("remote_python_mode") or "stdlib_fallback")
        console_bus.emit(
            "SYNC",
            f"Server sync {'OK' if synced_ok else 'WARNING'} ({len(to_upload)} uploaded, {len(skipped)} up-to-date, "
            f"hash={local_hash[:8]}, mode={mode_str}) in {elapsed}s",
            level="ok" if synced_ok else "warn",
        )
        return {
            "ok": synced_ok,
            "synced": synced_ok,
            "version": AUTOLITHO_SYNC_VERSION,
            "local_hash": local_hash,
            "local_hash8": local_hash[:8],
            "remote_hash": remote_hash_after,
            "remote_hash8": remote_hash_after[:8] if remote_hash_after else "",
            "uploaded_files": to_upload,
            "skipped_files": skipped,
            "changed_files": remaining_changed,
            "compile_ok": compile_ok,
            "compile_error": "" if compile_ok else (err_c or out_c).strip()[-240:],
            "remote_python_mode": mode_str,
            "remote_parity_python": str(probe_after.get("parity_python") or ""),
            "has_numpy": bool(probe_after.get("has_numpy", False)),
            "has_scipy": bool(probe_after.get("has_scipy", False)),
            "has_pil": bool(probe_after.get("has_pil", False)),
            "slitho_ok": bool(probe_after.get("slitho_ok", False)),
            "slitho_python": slitho_py,
            "host": str(probe_after.get("host") or host_name),
            "venv_bootstrapped": venv_bootstrapped,
            "venv_note": venv_note,
            "elapsed_sec": elapsed,
            "error": "" if synced_ok else (err_c.strip() or "Bundle hash mismatch after upload"),
        }
    finally:
        client.close()


def run_remote_smoke_check(ssh_manager: Any, timeout: float = 20.0) -> Dict[str, Any]:
    """Run a fast (<15s) remote syntax + parity self-check without checking out a heavy S-Litho simulation."""
    t0 = time.time()
    prof = getattr(ssh_manager, "profile", None)
    slitho_py = getattr(prof, "slitho_python", DEFAULT_SLITHO_PYTHON) if prof else DEFAULT_SLITHO_PYTHON
    client = ssh_manager._open_client(timeout=timeout)
    try:
        sl_q = shlex.quote(slitho_py)
        cmd = (
            f"if [ -x {sl_q} ]; then SL_VER=$({sl_q} --version 2>&1 | head -n 1); else SL_VER=MISSING; fi; "
            f"echo __SL_VER__=$SL_VER; "
            f"if [ -f ~/autolitho/worker/batch_daemon.py ]; then "
            f"  if [ -x ~/autolitho/venv/bin/python ]; then ~/autolitho/venv/bin/python ~/autolitho/worker/batch_daemon.py --self-check; "
            f"  elif [ -x /usr/bin/python3 ]; then /usr/bin/python3 ~/autolitho/worker/batch_daemon.py --self-check; "
            f"  else {sl_q} ~/autolitho/worker/batch_daemon.py --self-check; fi; "
            f"else echo '{{\"ok\": false, \"error\": \"batch_daemon.py missing\"}}'; fi"
        )
        rc, out, err = _exec_on_client(client, cmd, timeout=timeout)
        sl_ver = ""
        self_check: Dict[str, Any] = {}
        for ln in (out or "").splitlines():
            s = ln.strip()
            if s.startswith("__SL_VER__="):
                sl_ver = s.split("=", 1)[1].strip()
            elif s.startswith("{") and s.endswith("}"):
                try:
                    self_check = json.loads(s)
                except Exception:
                    pass
        ok = bool(rc == 0 and self_check.get("ok"))
        return {
            "ok": ok,
            "slitho_python_version": sl_ver,
            "slitho_ok": sl_ver not in ("", "MISSING"),
            "self_check": self_check,
            "elapsed_sec": round(time.time() - t0, 2),
            "error": "" if ok else (err.strip() or self_check.get("error", f"smoke rc={rc}")),
        }
    finally:
        client.close()


def pull_all_completed_batches(
    ssh_manager: Any,
    local_batches_dir: Path,
    include_running: bool = False,
    force: bool = False,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    """Pull all completed (or optionally running) detached server batches locally over ONE SSH/SFTP session."""
    local_batches_dir = Path(local_batches_dir).resolve()
    local_batches_dir.mkdir(parents=True, exist_ok=True)
    prof = getattr(ssh_manager, "profile", None)
    slitho_py = getattr(prof, "slitho_python", DEFAULT_SLITHO_PYTHON) if prof else DEFAULT_SLITHO_PYTHON

    pulled: List[Dict[str, Any]] = []
    skipped: List[str] = []

    client = ssh_manager._open_client(timeout=timeout)
    try:
        list_script = """
import glob, json, os
home = os.path.expanduser("~").rstrip("/")
out = []
for p in sorted(glob.glob(os.path.join(home, "autolitho", "batches", "*", "state.json")), reverse=True):
    try:
        st = json.load(open(p, "r", encoding="utf-8"))
        bdir = os.path.dirname(p)
        out.append({
            "batch_id": st.get("batch_id") or os.path.basename(bdir),
            "status": st.get("status", ""),
            "name": st.get("name", ""),
            "remote_dir": bdir,
        })
    except Exception:
        continue
print(json.dumps({"home": home, "batches": out}))
"""
        rc, out, err = _exec_on_client(client, _remote_python_cmd(slitho_py), stdin_data=list_script, timeout=timeout)
        if rc != 0:
            raise RuntimeError(err.strip() or out.strip() or f"Remote list failed (rc={rc})")
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        listing = json.loads(lines[-1]) if lines else {"batches": []}

        sftp = client.open_sftp()
        try:
            for b in listing.get("batches", []):
                bid = str(b.get("batch_id") or "")
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", bid):
                    continue
                status = str(b.get("status") or "").lower()
                if not include_running and status not in ("completed", "stopped", "budget_reached"):
                    continue
                ldir = (local_batches_dir / bid).resolve()
                if not ldir.is_relative_to(local_batches_dir):
                    continue
                if (ldir / "state.json").is_file() and not force:
                    skipped.append(bid)
                    continue
                ldir.mkdir(parents=True, exist_ok=True)
                rdir = str(b.get("remote_dir") or "")
                files_pulled = 0
                gds_count = 0
                for fname in sftp.listdir(rdir):
                    if not fname or "/" in fname or "\\" in fname or ".." in fname:
                        continue
                    # NEVER pull notify_secret.json back down!
                    if fname == "notify_secret.json":
                        continue
                    if fname.endswith((".json", ".csv", ".gds", ".log")):
                        lpath = (ldir / fname).resolve()
                        if not lpath.is_relative_to(ldir):
                            continue
                        sftp.get(posixpath.join(rdir, fname), str(lpath))
                        files_pulled += 1
                        if fname.endswith(".gds"):
                            gds_count += 1
                pulled.append({
                    "batch_id": bid,
                    "name": b.get("name", bid),
                    "status": status,
                    "local_dir": str(ldir),
                    "files_pulled": files_pulled,
                    "gds_files": gds_count,
                })
        finally:
            sftp.close()
    finally:
        client.close()

    return {
        "ok": True,
        "pulled": pulled,
        "skipped": skipped,
        "pulled_count": len(pulled),
        "skipped_count": len(skipped),
    }


# -------------------- Home Notification Config Validator & Redactor --------------------

def _is_blocked_host(hostname: str) -> bool:
    h = (hostname or "").strip().lower().rstrip(".").strip("[]")
    if not h or h in ("localhost", "localhost.localdomain", "metadata.google.internal"):
        return True
    if h.endswith(".local") or h.endswith(".internal"):
        return True
    if any(ch.isspace() for ch in h):
        return True
    try:
        ip = ipaddress.ip_address(h)
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        return bool(
            ip.is_private
            or ip.is_reserved
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_unspecified
            or ip.is_multicast
        )
    except ValueError:
        return False


def _validate_https_url(url: str, label: str = "URL", allowed_hosts: Optional[frozenset[str]] = None) -> Tuple[bool, str, str]:
    clean = (url or "").strip()
    if not clean or any(c in clean for c in ("\r", "\n", " ", "\t")):
        return False, "", f"{label} must be a valid single-line https:// URL."
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme.lower() != "https":
        return False, "", f"{label} must use https:// (insecure schemes like http:// or file:// are rejected)."
    host = (parsed.hostname or "").lower()
    if _is_blocked_host(host):
        return False, "", f"{label} host '{host}' is blocked for security (loopback/private/link-local/reserved)."
    if allowed_hosts is not None and host not in allowed_hosts:
        return False, "", f"{label} host '{host}' is not an official allowed endpoint."
    return True, clean, ""


def validate_notify_config(notify: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validate & normalize optional home-delivery notification settings (strict HTTPS / non-SSRF).

    Returns (ok, clean_dict_or_None, error_message).
    """
    if not notify or not isinstance(notify, dict):
        return True, None, ""
    if notify.get("enabled") is False:
        return True, None, ""

    channel = str(notify.get("channel") or "none").strip().lower()
    if channel in ("", "none"):
        return True, None, ""
    if channel not in ALLOWED_NOTIFY_CHANNELS:
        return False, None, f"Unsupported notification channel '{channel}'. Allowed: {', '.join(ALLOWED_NOTIFY_CHANNELS)}."

    if channel == "discord_webhook":
        raw_url = str(notify.get("webhook_url") or notify.get("url") or "").strip()
        ok, clean_url, err = _validate_https_url(raw_url, "Discord webhook URL", allowed_hosts=_DISCORD_HOSTS)
        if not ok:
            return False, None, err
        parsed = urllib.parse.urlparse(clean_url)
        if not parsed.path.startswith("/api/webhooks/"):
            return False, None, "Discord webhook URL path must start with /api/webhooks/."
        return True, {"channel": "discord_webhook", "webhook_url": clean_url}, ""

    if channel == "ntfy":
        raw_url = str(notify.get("url") or "").strip()
        raw_topic = str(notify.get("topic") or "").strip()
        if raw_url:
            ok, clean_url, err = _validate_https_url(raw_url, "ntfy URL")
            if not ok:
                return False, None, err
        elif raw_topic:
            if not _SAFE_TOPIC_RE.fullmatch(raw_topic):
                return False, None, "ntfy topic must be 3-64 characters of letters, digits, '-' or '_'."
            clean_url = f"https://ntfy.sh/{raw_topic}"
        else:
            return False, None, "ntfy requires either a topic name or an https:// URL."
        out: Dict[str, Any] = {"channel": "ntfy", "url": clean_url}
        tok = str(notify.get("token") or "").strip()
        if tok:
            if any(c in tok for c in ("\r", "\n")):
                return False, None, "Invalid ntfy bearer token."
            out["token"] = tok
        return True, out, ""

    if channel == "telegram":
        bot_token = str(notify.get("bot_token") or "").strip()
        chat_id = str(notify.get("chat_id") or "").strip()
        if not _TELEGRAM_TOKEN_RE.fullmatch(bot_token):
            return False, None, "Telegram bot_token format is invalid (expected <digits>:<token>)."
        if not _TELEGRAM_CHAT_RE.fullmatch(chat_id):
            return False, None, "Telegram chat_id must be a numeric ID or @channel name."
        return True, {"channel": "telegram", "bot_token": bot_token, "chat_id": chat_id}, ""

    if channel == "webhook_json":
        raw_url = str(notify.get("webhook_url") or notify.get("url") or "").strip()
        ok, clean_url, err = _validate_https_url(raw_url, "Webhook URL")
        if not ok:
            return False, None, err
        out = {"channel": "webhook_json", "webhook_url": clean_url}
        tok = str(notify.get("bearer_token") or notify.get("token") or "").strip()
        if tok:
            if any(c in tok for c in ("\r", "\n")):
                return False, None, "Invalid webhook bearer token."
            out["bearer_token"] = tok
        return True, out, ""

    if channel == "smtp":
        smtp_host = str(notify.get("smtp_host") or "").strip()
        if _is_blocked_host(smtp_host):
            return False, None, "SMTP host is missing or blocked."
        try:
            smtp_port = int(notify.get("smtp_port", 587))
        except (TypeError, ValueError):
            return False, None, "SMTP port must be an integer."
        if not (1 <= smtp_port <= 65535):
            return False, None, "SMTP port must be in 1..65535."
        smtp_user = str(notify.get("smtp_user") or "").strip()
        smtp_pass = str(notify.get("smtp_password") or "")
        to_email = str(notify.get("to_email") or "").strip()
        from_email = str(notify.get("from_email") or smtp_user).strip()
        if not smtp_user or not smtp_pass:
            return False, None, "SMTP requires smtp_user and smtp_password."
        if not _EMAIL_RE.fullmatch(to_email):
            return False, None, "SMTP to_email is invalid."
        if not _EMAIL_RE.fullmatch(from_email):
            return False, None, "SMTP from_email is invalid."
        return True, {
            "channel": "smtp",
            "smtp_host": smtp_host,
            "smtp_port": smtp_port,
            "smtp_user": smtp_user,
            "smtp_password": smtp_pass,
            "to_email": to_email,
            "from_email": from_email,
            "use_ssl": bool(notify.get("use_ssl", smtp_port == 465)),
        }, ""

    return False, None, f"Unhandled notification channel '{channel}'."


def redact_notify_config(notify: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a 100% secret-free summary safe for state.json, UI badges, and logs."""
    if not notify or not isinstance(notify, dict):
        return {"enabled": False, "channel": "none", "configured": False}
    channel = str(notify.get("channel") or "none").strip().lower()
    if channel in ("", "none") or notify.get("enabled") is False:
        return {"enabled": False, "channel": "none", "configured": False}
    return {"enabled": True, "channel": channel, "configured": True}


def build_remote_notify_secret_payload(notify: Optional[Dict[str, Any]]) -> Optional[str]:
    """Validate and serialize notification secrets for writing to a chmod 600 remote notify_secret.json file."""
    ok, clean, err = validate_notify_config(notify)
    if not ok:
        raise ValueError(err)
    if clean is None:
        return None
    return json.dumps(clean, indent=2)
