"""Portable, content-addressed snapshots of deterministic benchmark puzzles."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

from environment.puzzle_base import Puzzle
from environment.solver import _state_key, solve


SNAPSHOT_SCHEMA_VERSION = "deterministic_puzzle_snapshot_v1"


def _canonicalize(value: Any) -> Any:
    """Convert puzzle state data to deterministic JSON-compatible values."""
    if is_dataclass(value):
        return {
            field.name: _canonicalize(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Enum):
        return _canonicalize(value.value)
    if isinstance(value, dict):
        return {
            str(key): _canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_canonicalize(item) for item in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported snapshot value: {type(value).__name__}")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _state_id(state: Any) -> str:
    return hashlib.sha256(_canonical_json(_canonicalize(state))).hexdigest()


def snapshot_fingerprint(snapshot: dict) -> str:
    """Hash a snapshot independently of its stored fingerprint field."""
    payload = {
        key: value
        for key, value in snapshot.items()
        if key != "fingerprint_sha256"
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def build_puzzle_snapshot(puzzle: Puzzle) -> dict:
    """Capture all reachable deterministic semantics needed by analysis."""
    solver = solve(puzzle)
    state_ids = {
        key: _state_id(state)
        for key, state in solver.state_map.items()
    }
    initial_key = _state_key(puzzle.create_initial_state())
    states = []

    for key, state in solver.state_map.items():
        transitions = []
        valid_actions = puzzle.get_valid_actions(state)
        for action in valid_actions:
            next_state, reward, done = puzzle.step(state, action)
            next_key = _state_key(next_state)
            transitions.append({
                "action": action,
                "next_state_id": state_ids[next_key],
                "reward": reward,
                "done": done,
            })

        states.append({
            "state_id": state_ids[key],
            "state": _canonicalize(state),
            "observation": puzzle.get_observation(state),
            "valid_actions": valid_actions,
            "is_goal": puzzle.is_goal(state),
            "distance_to_goal": solver.get_distance(state),
            "optimal_action": solver.get_optimal_action(state),
            "transitions": transitions,
        })

    snapshot = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "puzzle_name": puzzle.name,
        "optimal_sequence": puzzle.optimal_sequence,
        "action_space": puzzle.get_action_space(),
        "initial_state_id": state_ids[initial_key],
        "reachable_state_count": len(states),
        "states": sorted(states, key=lambda item: item["state_id"]),
    }
    snapshot["fingerprint_sha256"] = snapshot_fingerprint(snapshot)
    return snapshot


def validate_puzzle_snapshot(snapshot: dict) -> None:
    """Reject malformed or modified puzzle snapshots."""
    if snapshot.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported puzzle snapshot schema: {snapshot.get('schema_version')!r}"
        )
    stored = snapshot.get("fingerprint_sha256")
    actual = snapshot_fingerprint(snapshot)
    if not stored or stored != actual:
        raise ValueError("Puzzle snapshot fingerprint does not match its contents")


class SnapshotPuzzle:
    """Puzzle-like replay adapter backed only by logged snapshot data."""

    def __init__(self, snapshot: dict):
        validate_puzzle_snapshot(snapshot)
        self.snapshot = snapshot
        self.name = snapshot["puzzle_name"]
        self.optimal_sequence = list(snapshot["optimal_sequence"])
        self._action_space = list(snapshot["action_space"])
        self._initial_state_id = snapshot["initial_state_id"]
        self._states = {
            state["state_id"]: state
            for state in snapshot["states"]
        }

    def create_initial_state(self) -> str:
        return self._initial_state_id

    def get_observation(self, state: str) -> str:
        return self._states[state]["observation"]

    def get_valid_actions(self, state: str) -> list[str]:
        return list(self._states[state]["valid_actions"])

    def get_action_space(self) -> list[str]:
        return list(self._action_space)

    def step(self, state: str, action: str) -> tuple[str, float, bool]:
        for transition in self._states[state]["transitions"]:
            if transition["action"] == action:
                return (
                    transition["next_state_id"],
                    transition["reward"],
                    transition["done"],
                )
        raise ValueError(f"Action {action!r} is not valid in snapshot state {state}")

    def is_goal(self, state: str) -> bool:
        return bool(self._states[state]["is_goal"])


class SnapshotSolver:
    """Solver-like adapter for distances and policy stored in a snapshot."""

    def __init__(self, snapshot: dict):
        validate_puzzle_snapshot(snapshot)
        self._states = {
            state["state_id"]: state
            for state in snapshot["states"]
        }
        # Analysis displays the number of reachable states through state_map.
        self.state_map = {state_id: state_id for state_id in self._states}

    def get_distance(self, state: str) -> int | None:
        return self._states[state]["distance_to_goal"]

    def get_optimal_action(self, state: str) -> str | None:
        return self._states[state]["optimal_action"]
