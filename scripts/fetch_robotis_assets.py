"""Fetch official ROBOTIS MuJoCo assets into third_party/."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPOS = (
    ("robotis_mujoco_menagerie", "https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie.git"),
    ("ai_sapiens", "https://github.com/ROBOTIS-GIT/ai_sapiens.git"),
)


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "third_party"
    root.mkdir(parents=True, exist_ok=True)
    for name, url in REPOS:
        target = root / name
        if target.exists():
            sys.stdout.write(f"[skip] {name} already exists at {target}\n")
            continue
        cmd = ["git"]
        if sys.platform == "win32":
            cmd += ["-c", "http.sslBackend=openssl"]
        cmd += ["clone", "--depth", "1", url, str(target)]
        sys.stdout.write(f"[clone] {url} -> {target}\n")
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
