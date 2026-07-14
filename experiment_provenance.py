"""Reproducibility metadata and checksums for experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT


PROVENANCE_SCHEMA_VERSION = "experiment_provenance_v1"
MANIFEST_SCHEMA_VERSION = "final_run_manifest_v1"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(timestamp: datetime) -> str:
    return timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize_run_name(name: str) -> str:
    """Convert a human run label to a safe, compact directory component."""
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not sanitized:
        raise ValueError("run_name must contain at least one letter or number")
    return sanitized[:64]


def resolve_run_output_dir(
    *,
    requested_output_dir: Path | None,
    log_dir: Path,
    started_at: datetime,
    run_id: str,
    run_name: str | None,
) -> Path:
    """Return an exact requested directory or a dated exploratory run folder."""
    if requested_output_dir is not None:
        return requested_output_dir
    label = sanitize_run_name(run_name) if run_name else None
    folder_name = f"{label}_{run_id}" if label else run_id
    utc_date = started_at.astimezone(timezone.utc).date().isoformat()
    return log_dir / utc_date / folder_name


def json_safe(value: Any) -> Any:
    """Convert argparse/config values to JSON-safe representations."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def _git_command(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_metadata() -> dict:
    """Record the exact source commit and whether the worktree was modified."""
    commit = _git_command("rev-parse", "HEAD")
    status = _git_command("status", "--porcelain=v1", "--untracked-files=all")
    status_lines = status.splitlines() if status else []
    return {
        "commit": commit,
        "dirty": bool(status_lines) if status is not None else None,
        "status_porcelain": status_lines,
    }


def dependency_lock_metadata() -> dict:
    lock_path = PROJECT_ROOT / "uv.lock"
    return {
        "path": "uv.lock",
        "sha256": sha256_file(lock_path) if lock_path.exists() else None,
    }


def build_provenance(
    *,
    run_id: str,
    started_at: datetime,
    argv: list[str],
    parsed_arguments: dict,
) -> dict:
    """Collect run-level provenance before any experiment output is written."""
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "run_id": run_id,
        "started_at_utc": utc_iso(started_at),
        "git": git_metadata(),
        "dependency_lock": dependency_lock_metadata(),
        "python": platform.python_version(),
        "argv": list(argv),
        "parsed_arguments": json_safe(parsed_arguments),
    }


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def relative_artifact_path(path: Path, manifest_path: Path) -> str:
    """Store paths relative to the manifest so archives remain movable."""
    import os

    return os.path.relpath(path.resolve(), manifest_path.parent.resolve())
