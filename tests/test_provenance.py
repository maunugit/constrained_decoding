"""Tests for publication-grade provenance, snapshots, and log selection."""

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest

import analyze
import model_artifact
from environment.benchmark_snapshot import (
    SnapshotPuzzle,
    SnapshotSolver,
    build_puzzle_snapshot,
    validate_puzzle_snapshot,
)
from environment.puzzles.easy_linear import EasyLinearFlatPuzzle
from experiment_provenance import (
    MANIFEST_SCHEMA_VERSION,
    PROVENANCE_SCHEMA_VERSION,
    resolve_run_output_dir,
    sanitize_run_name,
    sha256_file,
    write_json,
)
from log_selection import (
    latest_experiment_log,
    manifest_log_paths,
    validate_publication_log,
)


def test_snapshot_replays_optimal_path_without_current_puzzle_code():
    snapshot = build_puzzle_snapshot(EasyLinearFlatPuzzle())
    puzzle = SnapshotPuzzle(snapshot)
    solver = SnapshotSolver(snapshot)

    state = puzzle.create_initial_state()
    assert solver.get_distance(state) == len(puzzle.optimal_sequence)
    for action in puzzle.optimal_sequence:
        state, _reward, _done = puzzle.step(state, action)

    assert puzzle.is_goal(state)
    assert solver.get_distance(state) == 0


def test_snapshot_fingerprint_detects_modified_environment_data():
    snapshot = build_puzzle_snapshot(EasyLinearFlatPuzzle())
    modified = deepcopy(snapshot)
    modified["states"][0]["observation"] += " changed"

    with pytest.raises(ValueError, match="fingerprint"):
        validate_puzzle_snapshot(modified)


def test_analysis_uses_logged_snapshot():
    snapshot = build_puzzle_snapshot(EasyLinearFlatPuzzle())
    analyze._solver_cache.clear()

    puzzle, solver = analyze.get_puzzle_and_solver({
        "puzzle_name": snapshot["puzzle_name"],
        "puzzle_snapshot": snapshot,
    })

    assert isinstance(puzzle, SnapshotPuzzle)
    assert isinstance(solver, SnapshotSolver)


def test_analysis_rejects_unknown_puzzle_instead_of_falling_back():
    with pytest.raises(ValueError, match="Unknown puzzle"):
        analyze.get_puzzle_and_solver({"puzzle_name": "not_a_real_puzzle"})


def test_latest_log_uses_recorded_timestamp_not_filename(tmp_path: Path):
    older_dir = tmp_path / "2026-01-01" / "older-run"
    newer_dir = tmp_path / "2026-01-01" / "newer-run"
    older_dir.mkdir(parents=True)
    newer_dir.mkdir(parents=True)
    alphabetically_last = older_dir / "experiment_z_puzzle.json"
    actually_latest = newer_dir / "experiment_a_puzzle.json"
    write_json(alphabetically_last, {"timestamp_utc": "2026-01-01T10:00:00Z"})
    write_json(actually_latest, {"timestamp_utc": "2026-01-01T11:00:00Z"})

    assert latest_experiment_log(tmp_path) == actually_latest


def test_default_output_directory_groups_logs_by_utc_date_and_run():
    started_at = datetime(2026, 7, 10, 23, 30, tzinfo=timezone.utc)
    output = resolve_run_output_dir(
        requested_output_dir=None,
        log_dir=Path("logs"),
        started_at=started_at,
        run_id="20260710T233000Z_abcd1234",
        run_name="Qwen 7B calibration",
    )

    assert output == Path(
        "logs/2026-07-10/Qwen_7B_calibration_20260710T233000Z_abcd1234"
    )


def test_explicit_output_directory_is_used_exactly():
    output = resolve_run_output_dir(
        requested_output_dir=Path("artifacts/final_qwen7b"),
        log_dir=Path("logs"),
        started_at=datetime.now(timezone.utc),
        run_id="run-id",
        run_name="ignored for explicit output",
    )

    assert output == Path("artifacts/final_qwen7b")


def test_run_name_is_safe_as_one_directory_component():
    assert sanitize_run_name("../Pilot run #1") == "Pilot_run_1"
    with pytest.raises(ValueError, match="letter or number"):
        sanitize_run_name("../...")


def test_manifest_selects_only_named_logs_and_verifies_checksums(tmp_path: Path):
    selected = tmp_path / "selected.json"
    unselected = tmp_path / "unselected.json"
    write_json(selected, {"run_id": "run-1"})
    write_json(unselected, {"run_id": "pilot"})
    manifest_path = tmp_path / "manifest.json"
    write_json(manifest_path, {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": "run-1",
        "status": "complete",
        "selection_policy": "exact_files_only",
        "log_files": [{
            "path": selected.name,
            "sha256": sha256_file(selected),
        }],
    })

    _manifest, paths = manifest_log_paths(manifest_path)
    assert paths == [selected]
    assert unselected not in paths

    selected.write_text(json.dumps({"run_id": "modified"}))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        manifest_log_paths(manifest_path)


def test_publication_log_validation_requires_complete_local_provenance():
    snapshot = build_puzzle_snapshot(EasyLinearFlatPuzzle())
    manifest = {"run_id": "run-1"}
    log = {
        "log_schema_version": "experiment_log_v2_provenance",
        "run_id": "run-1",
        "backend": "llama-cpp-python",
        "model": "repo/model.gguf",
        "model_artifact": {"sha256": "model-hash"},
        "puzzle_snapshot": snapshot,
        "puzzle_fingerprint_sha256": snapshot["fingerprint_sha256"],
        "provenance": {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "started_at_utc": "2026-01-01T00:00:00Z",
            "argv": ["run_experiment.py"],
            "git": {"commit": "abc123", "dirty": False},
            "dependency_lock": {"sha256": "lock-hash"},
        },
        "generation": {
            "version": "sampling-v1",
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "max_tokens": 32,
            "base_seed": 123,
            "episode_seeds": [123, 124],
        },
    }

    validate_publication_log(log, manifest)
    log["provenance"]["git"]["dirty"] = True
    with pytest.raises(ValueError, match="dirty worktree"):
        validate_publication_log(log, manifest)
    log["provenance"]["git"]["dirty"] = False
    del log["model_artifact"]
    with pytest.raises(ValueError, match="model artifact checksum"):
        validate_publication_log(log, manifest)


def test_local_model_artifact_is_checksummed(monkeypatch, tmp_path: Path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fixed model bytes")
    monkeypatch.setattr(model_artifact, "MODEL_LOCAL_PATH", str(model_path))

    resolved_path, metadata = model_artifact.resolve_model_artifact()

    assert resolved_path == model_path
    assert metadata["source"] == "local_file"
    assert metadata["resolved_revision"] is None
    assert metadata["sha256"] == sha256_file(model_path)


def test_huggingface_model_revision_is_resolved_before_download(
    monkeypatch, tmp_path: Path
):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"repository model bytes")
    calls = {}

    class FakeInfo:
        sha = "immutable-commit"

    class FakeApi:
        def model_info(self, repo_id, revision):
            calls["model_info"] = (repo_id, revision)
            return FakeInfo()

    def fake_download(**kwargs):
        calls["download"] = kwargs
        return str(model_path)

    monkeypatch.setattr(model_artifact, "MODEL_LOCAL_PATH", "")
    monkeypatch.setattr(model_artifact, "MODEL_REPO", "owner/repo")
    monkeypatch.setattr(model_artifact, "MODEL_FILE", "model.gguf")
    monkeypatch.setattr(model_artifact, "MODEL_REVISION", "release-tag")
    monkeypatch.setattr(model_artifact, "HfApi", FakeApi)
    monkeypatch.setattr(model_artifact, "hf_hub_download", fake_download)

    _path, metadata = model_artifact.resolve_model_artifact()

    assert calls["model_info"] == ("owner/repo", "release-tag")
    assert calls["download"]["revision"] == "immutable-commit"
    assert metadata["requested_revision"] == "release-tag"
    assert metadata["resolved_revision"] == "immutable-commit"
