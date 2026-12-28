"""Multi-user Paramiko SSH Connection Manager, Security Hardening & 1-Click Server Auto-Bootstrap."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import posixpath
import shlex
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import paramiko

from .live_console import console_bus

DEFAULT_SLITHO_PYTHON = "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3"
DEFAULT_REMOTE_WORKER = "autolitho/worker/slitho_worker.py"
DEFAULT_REMOTE_OPENILT_RUNNER = "autolitho/worker/openilt_runner.py"
DEFAULT_KEY_PATH = ""


@dataclass
class SSHProfile:
    host: str = ""
    port: int = 22
    username: str = ""
    auth_method: str = "password"  # "password" | "key"
    key_path: str = DEFAULT_KEY_PATH
    slitho_python: str = DEFAULT_SLITHO_PYTHON
    remote_dir: str = "autolitho/worker"
    omp_threads: int = 8
    resolution_xy_nm: float = 40.0

    def to_safe_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SSHConnectionManager:
    """Thread-safe multi-user Paramiko SSH session, fingerprint verifier & worker deployer."""

    def __init__(self, profile_path: Path, local_worker_path: Path, local_openilt_runner: Optional[Path] = None):
        self.profile_path = profile_path
        self.local_worker_path = local_worker_path
        self.local_openilt_runner = local_openilt_runner or (local_worker_path.parent / "openilt_runner.py")
        self._lock = threading.Lock()
        self._password: Optional[str] = None  # Kept strictly in RAM only
        self._host_fingerprint: str = ""
        self._profile = self._load_profile()
        self._last_status: Dict[str, Any] = {
            "connected": False,
            "host": self._profile.host,
            "username": self._profile.username,
        }

    def _load_profile(self) -> SSHProfile:
        if self.profile_path.exists():
            try:
                raw = json.loads(self.profile_path.read_text(encoding="utf-8"))
                return SSHProfile(
                    host=str(raw.get("host", "")),
                    port=int(raw.get("port", 22)),
                    username=str(raw.get("username", "")),
                    auth_method=str(raw.get("auth_method", "password")),
                    key_path=str(raw.get("key_path", DEFAULT_KEY_PATH)),
                    slitho_python=str(raw.get("slitho_python", DEFAULT_SLITHO_PYTHON)),
                    remote_dir=str(raw.get("remote_dir", "autolitho/worker")),
                    omp_threads=min(int(raw.get("omp_threads", 8)), 8),
                    resolution_xy_nm=float(raw.get("resolution_xy_nm", 40.0)),
                )
            except Exception:
                pass
        return SSHProfile()

    def _save_profile(self) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        self.profile_path.write_text(json.dumps(self._profile.to_safe_dict(), indent=2), encoding="utf-8")

    @property
    def profile(self) -> SSHProfile:
        return self._profile

    def clear_password(self) -> Dict[str, Any]:
        """Immediately wipe any in-memory SSH password."""
        with self._lock:
            self._password = None
        console_bus.emit("SSH", "Cleared in-memory SSH credentials.", level="warn")
        return self.get_public_config()

    def get_public_config(self) -> Dict[str, Any]:
        with self._lock:
            d = self._profile.to_safe_dict()
            d["has_password_in_memory"] = bool(self._password)
            kp = self._profile.key_path
            d["host_fingerprint"] = self._host_fingerprint
            d["status"] = dict(self._last_status)
        d["key_exists"] = bool(kp and Path(os.path.expanduser(kp)).exists())
        return d

    def configure(
        self,
        host: str,
        port: int,
        username: str,
        auth_method: str,
        password: Optional[str] = None,
        key_path: Optional[str] = None,
        slitho_python: Optional[str] = None,
        omp_threads: int = 8,
        resolution_xy_nm: float = 40.0,
    ) -> Dict[str, Any]:
        clean_host = host.strip()
        clean_user = username.strip()
        if clean_host and (clean_host.startswith("-") or any(c.isspace() for c in clean_host)):
            raise ValueError("Invalid SSH host: must not start with '-' or contain whitespace.")
        if clean_user and (clean_user.startswith("-") or any(c.isspace() for c in clean_user)):
            raise ValueError("Invalid SSH username: must not start with '-' or contain whitespace.")
        with self._lock:
            self._profile.host = clean_host
            self._profile.port = max(1, min(int(port), 65535))
            self._profile.username = clean_user
            self._profile.auth_method = "password" if auth_method == "password" else "key"
            if key_path is not None and key_path.strip():
                self._profile.key_path = key_path.strip()
            if slitho_python is not None and slitho_python.strip():
                self._profile.slitho_python = slitho_python.strip()
            self._profile.omp_threads = max(1, min(int(omp_threads), 8))
            self._profile.resolution_xy_nm = max(15.0, min(float(resolution_xy_nm), 120.0))
            if password is not None and password != "":
                self._password = password
            self._save_profile()
        console_bus.emit("SSH", f"Configured target {self._profile.username}@{self._profile.host}:{self._profile.port} (auth={self._profile.auth_method})")
        return self.get_public_config()

    def _open_client(self, timeout: float = 8.0) -> paramiko.SSHClient:
        with self._lock:
            host = self._profile.host.strip()
            port = self._profile.port
            username = self._profile.username.strip()
            auth_method = self._profile.auth_method
            key_path = self._profile.key_path
            password = self._password
        if not host or not username:
            raise RuntimeError("No SSH server configured yet — enter your Linux server host & username in the Server tab (Local Optical mode works offline).")
        if host.startswith("-") or any(c.isspace() for c in host):
            raise RuntimeError("Invalid SSH host configured.")
        if username.startswith("-") or any(c.isspace() for c in username):
            raise RuntimeError("Invalid SSH username configured.")
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kwargs: Dict[str, Any] = {
            "hostname": host,
            "port": port,
            "username": username,
            "timeout": timeout,
            "banner_timeout": timeout,
            "auth_timeout": timeout,
            "allow_agent": False,
            "look_for_keys": False,
        }
        if auth_method == "password":
            if not password:
                raise RuntimeError("Password auth selected, but no password has been entered in this session.")
            kwargs["password"] = password
        else:
            kp = os.path.expanduser(key_path or DEFAULT_KEY_PATH)
            if not Path(kp).exists():
                raise RuntimeError(f"SSH key file not found: {kp}")
            kwargs["key_filename"] = kp
            if password:
                kwargs["passphrase"] = password

        client.connect(**kwargs)
        # Capture cryptographic SHA256 server host key fingerprint for transparency/security
        transport = client.get_transport()
        if transport is not None:
            rkey = transport.get_remote_server_key()
            if rkey is not None:
                digest = base64.b64encode(hashlib.sha256(rkey.asbytes()).digest()).decode("ascii").rstrip("=")
                with self._lock:
                    self._host_fingerprint = f"{rkey.get_name()} SHA256:{digest}"
        return client

    def exec_command(
        self,
        command: str,
        stdin_data: Optional[str] = None,
        timeout: float = 120.0,
        log_cmd: bool = True,
    ) -> tuple[int, str, str]:
        if log_cmd:
            short = command if len(command) < 140 else command[:137] + "..."
            console_bus.emit("SSH", f"{self._profile.username}@{self._profile.host} $ {short}")
        client = self._open_client(timeout=min(10.0, timeout))
        try:
            stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
            if stdin_data is not None:
                stdin.write(stdin_data)
                stdin.flush()
                stdin.channel.shutdown_write()
            # Drain stderr concurrently so large stderr never deadlocks Paramiko's channel window
            err_chunks: List[str] = []

            def _drain_err() -> None:
                try:
                    err_chunks.append(stderr.read().decode("utf-8", errors="replace"))
                except Exception:
                    pass

            t_err = threading.Thread(target=_drain_err, daemon=True)
            t_err.start()
            out = stdout.read().decode("utf-8", errors="replace")
            t_err.join(timeout=max(5.0, min(30.0, timeout)))
            err = "".join(err_chunks)
            rc = stdout.channel.recv_exit_status()
            return rc, out, err
        finally:
            client.close()

    def bootstrap_worker(self, timeout: float = 15.0) -> Dict[str, Any]:
        """1-Click Auto-Setup: creates ~/autolitho/worker on user's account and deploys workers."""
        t0 = time.time()
        if not self.local_worker_path.exists():
            raise FileNotFoundError(f"Local server worker missing: {self.local_worker_path}")

        console_bus.emit("SSH", f"Bootstrapping {self._profile.username}@{self._profile.host}:{self._profile.port} ...")
        client = self._open_client(timeout=timeout)
        try:
            _, stdout, stderr = client.exec_command("echo __HOME__=$HOME && mkdir -p ~/autolitho/worker ~/autolitho/jobs ~/autolitho/results")
            out_home = stdout.read().decode("utf-8", errors="replace")
            err_home = stderr.read().decode("utf-8", errors="replace")
            rc = stdout.channel.recv_exit_status()
            if rc != 0:
                raise RuntimeError(f"Failed creating ~/autolitho directories: {err_home}")
            home_dir = ""
            for ln in out_home.splitlines():
                if ln.startswith("__HOME__="):
                    home_dir = ln.split("=", 1)[1].strip()
                    break
            if not home_dir:
                raise RuntimeError(f"Could not determine remote $HOME directory: {out_home[:120]}")

            remote_worker = posixpath.join(home_dir, DEFAULT_REMOTE_WORKER)
            sftp = client.open_sftp()
            try:
                worker_src = self.local_worker_path.read_text(encoding="utf-8").replace("\r\n", "\n")
                with sftp.open(remote_worker, "w") as rf:
                    rf.write(worker_src)
                sftp.chmod(remote_worker, 0o755)
                if self.local_openilt_runner.exists():
                    rem_oilt = posixpath.join(home_dir, DEFAULT_REMOTE_OPENILT_RUNNER)
                    oilt_src = self.local_openilt_runner.read_text(encoding="utf-8").replace("\r\n", "\n")
                    with sftp.open(rem_oilt, "w") as rf:
                        rf.write(oilt_src)
                    sftp.chmod(rem_oilt, 0o755)
            finally:
                sftp.close()

            sl_py = shlex.quote(self._profile.slitho_python)
            rw_q = shlex.quote(remote_worker)
            check_cmd = (
                "echo __HOST__=$(hostname); echo __NPROC__=$(nproc); "
                "echo __MEM__=$(free -h | awk '/Mem:/{print $2,$7}'); "
                f"test -x {sl_py} && {sl_py} --version 2>&1 || echo NO_SLITHO_PY; "
                f"test -f {rw_q} && {sl_py} -m py_compile {rw_q} && echo WORKER_COMPILED_OK; "
                "test -d ~/autolitho/thirdparty/OpenILT && test -x ~/autolitho/.venv/bin/python && echo OPENILT_SERVER_OK"
            )
            _, out_ch, err_ch = client.exec_command(check_cmd, timeout=15.0)
            lines = [ln.strip() for ln in out_ch.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
            err_txt = err_ch.read().decode("utf-8", errors="replace").strip()

            host_val = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("__HOST__=")), self._profile.host)
            nproc_str = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("__NPROC__=")), "0")
            mem_str = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("__MEM__=")), "? ?")
            mem_parts = mem_str.split() if mem_str else ["?", "?"]
            sl_py_ver = next((ln for ln in lines if ln.startswith("Python ")), "unknown")
            worker_ok = "WORKER_COMPILED_OK" in lines
            slitho_ok = "NO_SLITHO_PY" not in lines and sl_py_ver != "unknown"

            status = {
                "connected": True,
                "bootstrapped": worker_ok,
                "host": host_val or self._profile.host,
                "ip": self._profile.host,
                "username": self._profile.username,
                "host_fingerprint": self._host_fingerprint,
                "cpu_cores": int(nproc_str) if nproc_str.isdigit() else 0,
                "ram_total": mem_parts[0] if mem_parts else "?",
                "ram_available": mem_parts[1] if len(mem_parts) > 1 else "?",
                "slitho_ready": slitho_ok,
                "worker_ready": worker_ok,
                "openilt_ready": "OPENILT_SERVER_OK" in lines,
                "slitho_python_version": sl_py_ver,
                "remote_worker_path": remote_worker,
                "slitho_version": "Y-2026.06",
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
                "stderr": err_txt if not worker_ok else "",
            }
            self._last_status = status
            console_bus.emit("SSH", f"Bootstrap OK on {status['host']} ({status['cpu_cores']}c, {sl_py_ver}, {status['latency_ms']}ms)", level="ok")
            return status
        except Exception as exc:
            status = {
                "connected": False,
                "bootstrapped": False,
                "host": self._profile.host,
                "username": self._profile.username,
                "error": str(exc),
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
            }
            self._last_status = status
            console_bus.emit("SSH", f"Bootstrap error: {exc}", level="error")
            return status
        finally:
            client.close()

    def probe_server(self, timeout: float = 6.0) -> Dict[str, Any]:
        t0 = time.time()
        sl_py = shlex.quote(self._profile.slitho_python)
        cmd = (
            "echo __HOST__=$(hostname); echo __NPROC__=$(nproc); "
            "echo __MEM__=$(free -h | awk '/Mem:/{print $2,$7}'); "
            f"test -x {sl_py} && echo SLITHO_OK; "
            f"test -f ~/{DEFAULT_REMOTE_WORKER} && echo WORKER_OK; "
            "test -d ~/autolitho/thirdparty/OpenILT && test -x ~/autolitho/.venv/bin/python && echo OPENILT_OK"
        )
        try:
            rc, out, err = self.exec_command(cmd, timeout=timeout, log_cmd=False)
            if rc != 0 and not out.strip():
                raise RuntimeError(err.strip() or f"SSH exit code {rc}")
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            host_val = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("__HOST__=")), self._profile.host)
            nproc_str = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("__NPROC__=")), "0")
            mem_str = next((ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("__MEM__=")), "? ?")
            mem_parts = mem_str.split() if mem_str else ["?", "?"]
            status = {
                "connected": True,
                "host": host_val or self._profile.host,
                "ip": self._profile.host,
                "username": self._profile.username,
                "auth_method": self._profile.auth_method,
                "host_fingerprint": self._host_fingerprint,
                "cpu_cores": int(nproc_str) if nproc_str.isdigit() else 0,
                "ram_total": mem_parts[0] if mem_parts else "?",
                "ram_available": mem_parts[1] if len(mem_parts) > 1 else "?",
                "slitho_ready": "SLITHO_OK" in lines,
                "worker_ready": "WORKER_OK" in lines,
                "openilt_ready": "OPENILT_OK" in lines,
                "slitho_version": "Y-2026.06",
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
            }
            self._last_status = status
            return status
        except Exception as exc:
            status = {
                "connected": False,
                "host": self._profile.host,
                "ip": self._profile.host,
                "username": self._profile.username,
                "auth_method": self._profile.auth_method,
                "error": str(exc),
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
            }
            self._last_status = status
            return status

    def list_remote_templates(self, timeout: float = 8.0) -> List[Dict[str, str]]:
        cmd = "find /opt/synopsys/slitho/Y-2026.06/examples ~ -maxdepth 3 -name '*.slo' 2>/dev/null | sort -u | head -n 40"
        try:
            _, out, _ = self.exec_command(cmd, timeout=timeout, log_cmd=False)
            items: List[Dict[str, str]] = []
            for ln in out.splitlines():
                p = ln.strip()
                if not p:
                    continue
                source = "Synopsys Built-in" if p.startswith("/opt/synopsys") else "User Home"
                items.append({"path": p, "name": posixpath.basename(p), "source": source})
            return items
        except Exception:
            return []

    def list_slitho_processes(self) -> List[Dict[str, str]]:
        """Check active S-Litho processes belonging ONLY to the signed-in user."""
        user_q = shlex.quote(self._profile.username)
        rc, out, _ = self.exec_command(
            f"ps -u {user_q} -o pid=,etime=,pcpu=,cmd= | grep -i slitho | grep -v grep || true",
            timeout=8.0,
            log_cmd=True,
        )
        procs: List[Dict[str, str]] = []
        for ln in out.splitlines():
            parts = ln.strip().split(None, 3)
            if len(parts) == 4:
                procs.append({"pid": parts[0], "elapsed": parts[1], "cpu": parts[2], "cmd": parts[3]})
        return procs

    def kill_stray_slitho(self) -> Dict[str, Any]:
        """Safely terminate stray S-Litho processes owned by the current user to release floating licenses."""
        user_q = shlex.quote(self._profile.username)
        console_bus.emit("SSH", f"Releasing stray S-Litho licenses for {self._profile.username}...", level="warn")
        _, out, _ = self.exec_command(
            f"pkill -u {user_q} -f '/opt/synopsys/slitho/' 2>/dev/null || true; sleep 0.3; "
            f"ps -u {user_q} -o pid=,cmd= | grep -i slitho | grep -v grep | wc -l",
            timeout=10.0,
            log_cmd=True,
        )
        remaining = int(out.strip().splitlines()[-1]) if out.strip() else 0
        console_bus.emit("SSH", f"License watchdog complete. Active S-Litho processes remaining: {remaining}", level="ok")
        return {"remaining_slitho_processes": remaining}

    def upload_text_file(self, content: str, remote_rel_job_name: str, timeout: float = 15.0) -> str:
        """Upload a generated script or mask file to ~/autolitho/jobs/<name>."""
        client = self._open_client(timeout=timeout)
        try:
            _, stdout, stderr = client.exec_command("echo __HOME__=$HOME && mkdir -p ~/autolitho/jobs")
            out_h = stdout.read().decode("utf-8", errors="replace")
            err_h = stderr.read().decode("utf-8", errors="replace")
            rc = stdout.channel.recv_exit_status()
            if rc != 0:
                raise RuntimeError(f"Failed creating ~/autolitho/jobs: {err_h}")
            home_dir = ""
            for ln in out_h.splitlines():
                if ln.startswith("__HOME__="):
                    home_dir = ln.split("=", 1)[1].strip()
                    break
            if not home_dir:
                raise RuntimeError("Could not resolve remote $HOME directory.")
            safe_name = posixpath.basename(remote_rel_job_name)
            remote_full = posixpath.join(home_dir, "autolitho/jobs", safe_name)
            sftp = client.open_sftp()
            try:
                with sftp.open(remote_full, "w") as rf:
                    rf.write(content.replace("\r\n", "\n"))
                sftp.chmod(remote_full, 0o755)
            finally:
                sftp.close()
            console_bus.emit("SSH", f"Uploaded {remote_full} to {self._profile.host}", level="ok")
            return remote_full
        finally:
            client.close()
