"""Timestamp-safe log discovery and exact manifest-based artifact selection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from experiment_provenance import (
    MANIFEST_SCHEMA_VERSION,
    PROVENANCE_SCHEMA_VERSION,
    sha256_file,
)
from environment.benchmark_snapshot import validate_puzzle_snapshot


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _parse_iso_timestamp(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def log_timestamp(path: Path) -> datetime:
    """Read a log's recorded timestamp, falling back to mtime only if absent."""
    try:
        data = load_json(path)
    except (OSError, json.JSONDecodeError):
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)

    candidates = [
        data.get("timestamp_utc"),
        data.get("run_started_at_utc"),
        (data.get("provenance") or {}).get("started_at_utc"),
    ]
    for value in candidates:
        if isinstance(value, str):
            try:
                return _parse_iso_timestamp(value)
            except ValueError:
                pass

    legacy = data.get("timestamp")
    if isinstance(legacy, str):
        try:
            return datetime.strptime(legacy, "%Y%m%d_%H%M%S").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def latest_experiment_log(log_dir: Path) -> Path:
    logs = list(log_dir.rglob("experiment_*.json"))
    if not logs:
        raise FileNotFoundError(f"No experiment logs found in {log_dir}")
    return max(
        logs,
        key=lambda path: (log_timestamp(path), path.stat().st_mtime, path.name),
    )


def manifest_log_paths(manifest_path: Path) -> tuple[dict, list[Path]]:
    """Resolve and checksum-verify the exact logs named by a run manifest."""
    manifest_path = manifest_path.resolve()
    manifest = load_json(manifest_path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported run manifest schema: {manifest.get('schema_version')!r}"
        )
    if manifest.get("status") != "complete":
        raise ValueError("Run manifest is not marked complete")
    if manifest.get("selection_policy") != "exact_files_only":
        raise ValueError("Run manifest does not use exact-files-only selection")
    entries = manifest.get("log_files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Run manifest must contain a non-empty log_files list")

    paths: list[Path] = []
    seen: set[Path] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Every manifest log entry must contain a path")
        path = (manifest_path.parent / entry["path"]).resolve()
        if path in seen:
            raise ValueError(f"Duplicate log in manifest: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Manifest-selected log does not exist: {path}")
        expected_hash = entry.get("sha256")
        if expected_hash and sha256_file(path) != expected_hash:
            raise ValueError(f"Checksum mismatch for manifest-selected log: {path}")
        seen.add(path)
        paths.append(path)
    return manifest, paths


def validate_publication_log(log_data: dict, manifest: dict) -> None:
    """Require provenance needed for a publication-facing manifest export."""
    if log_data.get("log_schema_version") != "experiment_log_v2_provenance":
        raise ValueError("Manifest-selected log is not publication-schema v2")
    run_id = manifest.get("run_id")
    if not run_id or log_data.get("run_id") != run_id:
        raise ValueError("Manifest and log run_id values do not match")

    provenance = log_data.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Manifest-selected log lacks run provenance")
    if provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        raise ValueError("Manifest-selected log has unsupported provenance schema")
    git = provenance.get("git")
    lock = provenance.get("dependency_lock")
    if not isinstance(git, dict) or not git.get("commit") or "dirty" not in git:
        raise ValueError("Manifest-selected log lacks Git commit/dirty provenance")
    if git.get("dirty") is not False:
        raise ValueError(
            "Publication export refuses a run captured from a dirty worktree"
        )
    if not isinstance(lock, dict) or not lock.get("sha256"):
        raise ValueError("Manifest-selected log lacks dependency-lock checksum")
    if not provenance.get("argv") or not provenance.get("started_at_utc"):
        raise ValueError("Manifest-selected log lacks CLI or UTC timestamp provenance")

    snapshot = log_data.get("puzzle_snapshot")
    if not isinstance(snapshot, dict) or not snapshot.get("fingerprint_sha256"):
        raise ValueError("Manifest-selected log lacks a versioned puzzle snapshot")
    validate_puzzle_snapshot(snapshot)
    if log_data.get("puzzle_fingerprint_sha256") != snapshot["fingerprint_sha256"]:
        raise ValueError("Top-level puzzle fingerprint does not match the snapshot")

    manifest_provenance = manifest.get("provenance") or {}
    if manifest_provenance:
        if manifest_provenance.get("git") != git:
            raise ValueError("Manifest and log Git provenance do not match")
        if manifest_provenance.get("dependency_lock") != lock:
            raise ValueError("Manifest and log dependency-lock provenance do not match")

    is_local_model = log_data.get("backend") == "llama-cpp-python"
    if is_local_model:
        artifact = log_data.get("model_artifact")
        if not isinstance(artifact, dict) or not artifact.get("sha256"):
            raise ValueError("Model-backed log lacks a model artifact checksum")
        if (
            artifact.get("source") == "huggingface_hub"
            and not artifact.get("resolved_revision")
        ):
            raise ValueError("Hugging Face model artifact lacks a resolved revision")

    generation = log_data.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("Manifest-selected log lacks generation settings")
    if is_local_model:
        if not generation.get("version"):
            raise ValueError("Local-model log lacks a generation configuration version")
        required_sampling = {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "max_tokens",
            "base_seed",
            "episode_seeds",
        }
        missing = sorted(required_sampling - generation.keys())
        if missing:
            raise ValueError(f"Log lacks explicit generation fields: {missing}")
