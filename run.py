"""One-command launcher for AutoLitho Studio (Local FastAPI + Campus SSH Injector)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    port = int(os.environ.get("AUTOLITHO_PORT", "8088"))
    host = os.environ.get("AUTOLITHO_HOST", "127.0.0.1")
    print("=" * 68)
    print(f"  AutoLitho Studio v6.2 at:     http://{host}:{port}")
    print("  Offline Local Optical Engine: READY (Abbe-Hopkins 128x128)")
    print("  Campus Synopsys S-Litho SSH:  Configure in Advanced -> Server")
    print("=" * 68)
    uvicorn.run("backend.app:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
