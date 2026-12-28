"""Save / Load / Export manager for reproducible .autolitho.json workspace projects."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List


def _slugify(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return clean[:48] or f"project_{int(time.time())}"


class ProjectStore:
    def __init__(self, projects_dir: Path):
        self.projects_dir = projects_dir
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def list_projects(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for fp in sorted(self.projects_dir.glob("*.autolitho.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                items.append({
                    "id": data.get("id", fp.stem.replace(".autolitho", "")),
                    "name": data.get("name", fp.stem),
                    "saved_at": data.get("saved_at", ""),
                    "layout_name": data.get("layout", {}).get("name", "Unknown"),
                    "engine_mode": data.get("engine_mode", "local"),
                    "best_score": data.get("best_metrics", {}).get("composite_score"),
                    "epe_mean_nm": data.get("best_metrics", {}).get("epe_mean_nm"),
                    "notes": data.get("notes", ""),
                })
            except Exception:
                continue
        return items

    def save_project(self, name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        pid = f"{_slugify(name)}_{int(time.time()) % 100000}"
        doc = {
            "schema": "autolitho.project.v2",
            "id": pid,
            "name": name.strip() or pid,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **payload,
        }
        fp = self.projects_dir / f"{pid}.autolitho.json"
        fp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return doc

    def load_project(self, project_id: str) -> Dict[str, Any]:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", project_id or "")
        if not safe_id:
            raise FileNotFoundError(f"Project '{project_id}' not found")
        fp = (self.projects_dir / f"{safe_id}.autolitho.json").resolve()
        if not fp.is_relative_to(self.projects_dir.resolve()) or not fp.is_file():
            raise FileNotFoundError(f"Project '{project_id}' not found")
        return json.loads(fp.read_text(encoding="utf-8"))

    def delete_project(self, project_id: str) -> bool:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", project_id or "")
        if not safe_id:
            return False
        fp = (self.projects_dir / f"{safe_id}.autolitho.json").resolve()
        if fp.is_relative_to(self.projects_dir.resolve()) and fp.is_file():
            fp.unlink()
            return True
        return False
