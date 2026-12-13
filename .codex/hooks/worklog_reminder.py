"""Advisory root ledger check. A Stop hook cannot attribute existing changes to a turn."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

WORKLOG_NAME = "WORKLOG.md"


def emit(payload: dict[str, Any] | None = None) -> None:
    """Codex Stop hooks expect JSON on stdout for exit code 0."""
    print(json.dumps(payload or {}))


def run_git(cwd: Path | None, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        timeout=5,
        check=False,
    )


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        emit()
        return 0

    # Codex sets this after a Stop hook has already continued the same turn.
    # Never block a second time, otherwise a reminder could loop forever.
    if payload.get("stop_hook_active"):
        emit()
        return 0

    try:
        # Prefer the cwd supplied by Codex, then let git resolve the repository root.
        cwd_value = payload.get("cwd")
        cwd = Path(cwd_value) if isinstance(cwd_value, str) and cwd_value else None

        root_result = run_git(cwd, "rev-parse", "--show-toplevel")
        if root_result.returncode != 0:
            emit()
            return 0

        root_text = root_result.stdout.strip()
        if not root_text:
            emit()
            return 0
        root = Path(root_text)

        status = run_git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
        if status.returncode:
            emit()
            return 0

        records = iter(status.stdout.split("\0"))
        changed = set()
        for record in records:
            if record:
                changed.add(record[3:])
                if set(record[:2]) & {"R", "C"}:
                    source = next(records)
                    if "R" in record[:2]:
                        changed.add(source)

        worklog_touched = WORKLOG_NAME in changed
        project_changed = any(not name.lower().endswith(".md") for name in changed)
        if project_changed and not worklog_touched and (root / WORKLOG_NAME).is_file():
            # git status omits skip-worktree files; compare the filtered blob to the index.
            indexed = run_git(root, "rev-parse", "--verify", f":{WORKLOG_NAME}")
            if indexed.returncode == 0:
                current = run_git(root, "hash-object", "--", WORKLOG_NAME)
                if current.returncode != 0:
                    emit()
                    return 0
                worklog_touched = current.stdout.strip() != indexed.stdout.strip()

        if project_changed and not worklog_touched:
            emit({"systemMessage": "工作树含非 Markdown 变更。若由本轮产生，请同步根目录 WORKLOG.md，记录目标、状态、验证与下一步。"})
            return 0

    except Exception:
        # Reminder only: any unexpected problem must not prevent the turn from ending.
        emit()
        return 0

    emit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
