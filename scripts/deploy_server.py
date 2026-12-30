#!/usr/bin/env python3
"""AutoLitho Studio v6.6 — Standalone 1-Click Campus Linux Server Deploy & Sync CLI.

Usage:
    python scripts/deploy_server.py --stage              # Offline at home: verify syntax & stage SHA-256 manifest
    python scripts/deploy_server.py --check              # Check SSH sync status, parity mode & S-Litho binary
    python scripts/deploy_server.py --deploy             # Default: delta-sync ~/autolitho/{core,worker} + smoke check
    python scripts/deploy_server.py --deploy --bootstrap-venv   # Sync + bootstrap ~/autolitho/venv (numpy/scipy/pillow)
    python scripts/deploy_server.py --smoke              # Quick remote syntax & parity smoke test
    python scripts/deploy_server.py --pull-all           # Pull all completed detached server batches locally

Security:
    - Reads saved connection profile from %LOCALAPPDATA%\\AutoLithoStudio\\ssh_profile.json (or data/ssh_profile.json)
    - Accepts CLI overrides (--host, --port, --user, --key-path, --password-env)
    - NEVER hardcodes any IP address, username, or password; NEVER prints credentials!
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.server_sync import (
    AUTOLITHO_SYNC_VERSION,
    check_remote_sync_status,
    compute_bundle_manifest,
    pull_all_completed_batches,
    run_remote_smoke_check,
    sync_server_core,
    verify_local_bundle_syntax,
)
from backend.ssh_manager import SSHConnectionManager


def _default_profile_path(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        cand = Path(local_app) / "AutoLithoStudio" / "ssh_profile.json"
        if cand.is_file():
            return cand
    repo_prof = REPO_ROOT / "data" / "ssh_profile.json"
    if repo_prof.is_file():
        return repo_prof
    if local_app:
        return Path(local_app) / "AutoLithoStudio" / "ssh_profile.json"
    return repo_prof


def _default_batches_dir(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        cand = Path(local_app) / "AutoLithoStudio" / "batches"
        if cand.parent.exists():
            return cand
    return REPO_ROOT / "data" / "batches"


def _build_ssh_manager(args: argparse.Namespace) -> SSHConnectionManager:
    prof_path = _default_profile_path(args.profile)
    worker_path = REPO_ROOT / "server_worker" / "slitho_worker.py"
    openilt_path = REPO_ROOT / "server_worker" / "openilt_runner.py"
    mgr = SSHConnectionManager(prof_path, worker_path, openilt_path)

    prof = mgr.profile
    host = (args.host or prof.host or "").strip()
    user = (args.user or prof.username or "").strip()
    port = int(args.port if args.port is not None else prof.port)
    auth_method = (args.auth_method or prof.auth_method or "password").strip().lower()
    key_path = args.key_path if args.key_path is not None else prof.key_path
    slitho_py = args.slitho_python if args.slitho_python is not None else prof.slitho_python

    if not host or not user:
        raise RuntimeError(
            f"No SSH host/user configured in {prof_path}. "
            "Pass --host <hostname> --user <username> (or configure once in AutoLitho Studio Server tab)."
        )

    password: Optional[str] = None
    if args.password_env:
        password = os.environ.get(args.password_env)
        if password is None:
            raise RuntimeError(f"Environment variable '{args.password_env}' is not set.")
    elif auth_method == "password":
        if sys.stdin.isatty():
            password = getpass.getpass(f"SSH password for {user}@{host}: ")
        else:
            raise RuntimeError(
                "Password auth selected in non-interactive mode. Set --password-env <ENV_VAR> or use --auth-method key."
            )

    # Apply overrides strictly in-memory when CLI overrides are passed (avoid mutating saved profile unexpectedly)
    mgr._profile.host = host
    mgr._profile.port = max(1, min(port, 65535))
    mgr._profile.username = user
    mgr._profile.auth_method = "password" if auth_method == "password" else "key"
    if key_path:
        mgr._profile.key_path = key_path
    if slitho_py:
        mgr._profile.slitho_python = slitho_py
    if password is not None:
        mgr._password = password
    return mgr


def _cmd_stage(stage_out: Optional[str]) -> int:
    ok_syn, errors = verify_local_bundle_syntax(REPO_ROOT)
    manifest = compute_bundle_manifest(REPO_ROOT)
    out_path = Path(stage_out).resolve() if stage_out else (REPO_ROOT / "data" / "staged_server_manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staged = {
        **manifest,
        "staged_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "syntax_ok": ok_syn,
        "syntax_errors": errors,
    }
    out_path.write_text(json.dumps(staged, indent=2), encoding="utf-8")

    print(f"AutoLitho Server Bundle v{AUTOLITHO_SYNC_VERSION} — Offline Stage Check")
    print(f"  Bundle SHA-256 : {manifest['bundle_hash']} ({manifest['bundle_hash8']})")
    print(f"  Files tracked  : {manifest['file_count']}")
    print(f"  Syntax check   : {'PASS' if ok_syn else 'FAIL'}")
    print(f"  Manifest saved : {out_path}")
    if errors:
        for e in errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
        return 1
    return 0


def _cmd_check(mgr: SSHConnectionManager, as_json: bool) -> int:
    st = check_remote_sync_status(mgr, repo_root=REPO_ROOT)
    if as_json:
        print(json.dumps(st, indent=2))
        return 0 if st.get("ok") else 1
    print(f"Campus Server Sync Status ({mgr.profile.username}@{mgr.profile.host}:{mgr.profile.port})")
    if not st.get("connected"):
        print(f"  Connected      : NO ({st.get('error', 'unreachable')})", file=sys.stderr)
        return 1
    print(f"  Connected      : YES ({st.get('host')})")
    print(f"  Sync State     : {'SYNCED' if st['synced'] else 'OUTDATED'} (local={st['local_hash8']} vs remote={st['remote_hash8'] or 'none'})")
    print(f"  Changed Files  : {len(st['changed_files'])}" + (f" -> {', '.join(st['changed_files'][:5])}" if st["changed_files"] else ""))
    print(f"  Python Parity  : {st['remote_python_mode']} (numpy={st['has_numpy']}, scipy={st['has_scipy']}, pil={st['has_pil']})")
    if st.get("remote_parity_python"):
        print(f"  Parity Python  : {st['remote_parity_python']}")
    print(f"  S-Litho Binary : {'READY' if st['slitho_ok'] else 'NOT FOUND'} ({st['slitho_python']})")
    return 0


def _cmd_deploy(mgr: SSHConnectionManager, force: bool, bootstrap_venv: bool, run_smoke: bool, as_json: bool) -> int:
    ok_syn, errors = verify_local_bundle_syntax(REPO_ROOT)
    if not ok_syn:
        for e in errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        return 1

    rep = sync_server_core(mgr, force=force, bootstrap_venv=bootstrap_venv, repo_root=REPO_ROOT)
    smoke_rep = None
    if run_smoke and rep.get("ok"):
        smoke_rep = run_remote_smoke_check(mgr)
        rep["smoke"] = smoke_rep

    if as_json:
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") and (smoke_rep is None or smoke_rep.get("ok")) else 1

    print(f"AutoLitho Server Deploy v{AUTOLITHO_SYNC_VERSION} -> {rep.get('host') or mgr.profile.host}")
    print(f"  Sync Result    : {'SYNCED' if rep.get('synced') else 'FAILED'} (hash={rep.get('local_hash8')})")
    print(f"  Uploaded Files : {len(rep.get('uploaded_files', []))} | Up-to-date: {len(rep.get('skipped_files', []))}")
    print(f"  Compile Check  : {'PASS' if rep.get('compile_ok') else 'FAIL'}")
    print(f"  Python Parity  : {rep.get('remote_python_mode')} (numpy={rep.get('has_numpy')}, scipy={rep.get('has_scipy')})")
    print(f"  S-Litho Binary : {'READY' if rep.get('slitho_ok') else 'NOT FOUND'}")
    if rep.get("venv_note"):
        print(f"  Venv Bootstrap : {rep['venv_note']}")
    if smoke_rep is not None:
        sc = smoke_rep.get("self_check") or {}
        print(f"  Smoke Check    : {'PASS' if smoke_rep.get('ok') else 'FAIL'} ({sc.get('runtime_mode', '?')}, {smoke_rep.get('elapsed_sec')}s)")
    print(f"  Elapsed        : {rep.get('elapsed_sec')}s")
    if not rep.get("ok"):
        print(f"  [ERROR] {rep.get('error')}", file=sys.stderr)
        return 1
    return 0 if (smoke_rep is None or smoke_rep.get("ok")) else 1


def _cmd_smoke(mgr: SSHConnectionManager, as_json: bool) -> int:
    rep = run_remote_smoke_check(mgr)
    if as_json:
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1
    sc = rep.get("self_check") or {}
    print(f"Remote Smoke Check ({mgr.profile.host})")
    print(f"  Status         : {'PASS' if rep.get('ok') else 'FAIL'}")
    print(f"  S-Litho Python : {rep.get('slitho_python_version') or 'MISSING'}")
    print(f"  Runtime Mode   : {sc.get('runtime_mode', 'unknown')} (core_dir={sc.get('core_dir', '')})")
    print(f"  Elapsed        : {rep.get('elapsed_sec')}s")
    if not rep.get("ok"):
        print(f"  [ERROR] {rep.get('error')}", file=sys.stderr)
        return 1
    return 0


def _cmd_pull_all(mgr: SSHConnectionManager, batches_dir: Path, include_running: bool, force: bool, as_json: bool) -> int:
    rep = pull_all_completed_batches(mgr, batches_dir, include_running=include_running, force=force)
    if as_json:
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1
    print(f"Pull Completed Server Batches -> {batches_dir}")
    print(f"  Pulled         : {rep['pulled_count']} | Already local (skipped): {rep['skipped_count']}")
    for b in rep["pulled"]:
        print(f"    - {b['batch_id']} [{b['status']}] ({b['files_pulled']} files, {b['gds_files']} .gds) -> {b['local_dir']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AutoLitho Studio v6.6 — Campus Linux Server Deploy, Sync & Batch Pull CLI",
    )
    act = p.add_argument_group("Actions (default: --deploy)")
    act.add_argument("--stage", action="store_true", help="Offline: verify bundle syntax and write local SHA-256 manifest")
    act.add_argument("--stage-out", default=None, help="Output path for --stage manifest JSON")
    act.add_argument("--check", action="store_true", help="SSH status check: local vs remote hash, parity mode & S-Litho")
    act.add_argument("--deploy", action="store_true", help="Delta-sync ~/autolitho/{core,worker} and run remote smoke check")
    act.add_argument("--smoke", action="store_true", help="Run fast remote syntax & daemon self-check")
    act.add_argument("--bootstrap-venv", action="store_true", help="Create user-space ~/autolitho/venv with numpy/scipy/pillow")
    act.add_argument("--pull-all", action="store_true", help="Pull all completed server batches locally")

    opts = p.add_argument_group("Connection & Options")
    opts.add_argument("--profile", default=None, help="Path to ssh_profile.json (default: %%LOCALAPPDATA%%\\AutoLithoStudio\\ssh_profile.json)")
    opts.add_argument("--host", default=None, help="Override SSH hostname/IP")
    opts.add_argument("--port", type=int, default=None, help="Override SSH port")
    opts.add_argument("--user", default=None, help="Override SSH username")
    opts.add_argument("--auth-method", choices=["password", "key"], default=None, help="Override SSH auth method")
    opts.add_argument("--key-path", default=None, help="Override SSH private key path")
    opts.add_argument("--slitho-python", default=None, help="Override remote slitho_python3 path")
    opts.add_argument("--password-env", default=None, help="Read SSH password/passphrase from this environment variable")
    opts.add_argument("--batches-dir", default=None, help="Local directory for --pull-all downloads")
    opts.add_argument("--include-running", action="store_true", help="With --pull-all, also pull currently running batches")
    opts.add_argument("--force", action="store_true", help="Force upload all files (--deploy) or re-download (--pull-all)")
    opts.add_argument("--no-smoke", action="store_true", help="Skip post-deploy remote smoke check")
    opts.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.stage:
        return _cmd_stage(args.stage_out)

    try:
        mgr = _build_ssh_manager(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    try:
        if args.check:
            return _cmd_check(mgr, as_json=args.json)
        if args.smoke and not args.deploy and not args.bootstrap_venv:
            return _cmd_smoke(mgr, as_json=args.json)
        if args.pull_all:
            return _cmd_pull_all(
                mgr,
                batches_dir=_default_batches_dir(args.batches_dir),
                include_running=args.include_running,
                force=args.force,
                as_json=args.json,
            )
        # Default action: --deploy (or --bootstrap-venv)
        return _cmd_deploy(
            mgr,
            force=args.force,
            bootstrap_venv=args.bootstrap_venv,
            run_smoke=(not args.no_smoke),
            as_json=args.json,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
