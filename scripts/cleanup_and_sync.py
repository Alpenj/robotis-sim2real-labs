"""Automated Git hygiene: prune merged branches and sync main/tags."""

from __future__ import annotations

import platform
import subprocess
import sys


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    prefix = ["git"]
    if platform.system() == "Windows":
        prefix.extend(["-c", "http.sslBackend=openssl"])
    return subprocess.run([*prefix, *args], text=True, capture_output=True, check=check)


def main() -> int:
    _git("fetch", "origin", "--prune", "--tags", "--force")
    _git("checkout", "main")
    _git("pull", "--ff-only", "origin", "main")

    # Delete merged local branches except main
    merged_local = _git("branch", "--merged", "main").stdout.splitlines()
    for raw in merged_local:
        name = raw.strip().lstrip("* ")
        if name and name != "main":
            _git("branch", "-d", name, check=False)
            sys.stdout.write(f"[deleted local] {name}\n")

    # Delete merged remote feature/wip branches
    merged_remote = _git("branch", "-r", "--merged", "origin/main").stdout.splitlines()
    for raw in merged_remote:
        ref = raw.strip()
        if "->" in ref or ref in ("", "origin/main"):
            continue
        if ref.startswith("origin/"):
            branch = ref.removeprefix("origin/")
            if branch.startswith(("feat/", "wip/", "fix/", "docs/")):
                _git("push", "origin", "--delete", branch, check=False)
                sys.stdout.write(f"[deleted remote] {branch}\n")

    sys.stdout.write("[ok] main synced and merged branches pruned.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
