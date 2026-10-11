"""Shared helpers: frozen-log loading, puzzle lookup, flat<->param action mapping,
and exact reconstruction of the prompts the agents received."""

from __future__ import annotations

import glob
import importlib
import inspect
import json
from functools import lru_cache
from pathlib import Path

from environment.puzzle_base import Puzzle
from environment.solver import _state_key, solve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "final_thesis-experiments-v1"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "representation_analysis"

FAMILIES = ["easy_linear", "medium_branching", "medium_backtracking", "moderate_legality"]
RENDERINGS = ["flat", "param"]
RUN_DIRS = {
    "7b": "final_qwen2.5_7b_q4km",
    "72b": "final_qwen2.5_72b_q4km",
    "random": "final_random_valid",
}
# Condition order inside each log's "results" list.
CONDITION_INDEX = {"unconstrained": 0, "canonical_choice": 1, "state_valid_choice": 2}

# Pinned artifact of the final 7B run (from its run manifest).
MODEL_7B = {
    "repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
    "file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "revision": "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031",
    "sha256": "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
}


@lru_cache(maxsize=None)
def load_puzzle(name: str) -> Puzzle:
    family = name.rsplit("_", 1)[0]
    module = importlib.import_module(f"environment.puzzles.{family}")
    for _, cls in inspect.getmembers(module, inspect.isclass):
        if (
            issubclass(cls, Puzzle)
            and not inspect.isabstract(cls)
            and cls.__module__ == module.__name__
            and cls().name == name
        ):
            return cls()
    raise KeyError(name)


@lru_cache(maxsize=None)
def param_to_flat(family: str) -> dict[str, str]:
    """Map each parameterized action string to its flat counterpart.

    Two actions correspond when they lead from the same state to the same
    successor state. Raises if the correspondence is not one-to-one.
    """
    flat, param = load_puzzle(f"{family}_flat"), load_puzzle(f"{family}_param")
    mapping: dict[str, str] = {}
    for state in solve(flat).state_map.values():
        by_successor = {
            _state_key(flat.step(state, a)[0]): a for a in flat.get_valid_actions(state)
        }
        for a in param.get_valid_actions(state):
            f = by_successor[_state_key(param.step(state, a)[0])]
            if mapping.setdefault(a, f) != f:
                raise ValueError(f"Ambiguous mapping for {a!r} in {family}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"Mapping for {family} is not one-to-one")
    return mapping


@lru_cache(maxsize=None)
def flat_to_param(family: str) -> dict[str, str]:
    return {f: p for p, f in param_to_flat(family).items()}


def to_flat(family: str, rendering: str, action: str) -> str:
    return action if rendering == "flat" else param_to_flat(family).get(action, action)


def translate(family: str, src: str, dst: str, action: str) -> str:
    if src == dst:
        return action
    if src == "param":
        return param_to_flat(family)[action]
    return flat_to_param(family)[action]


@lru_cache(maxsize=None)
def load_log(model: str, rendering: str) -> dict:
    paths = glob.glob(str(ARTIFACT_DIR / RUN_DIRS[model] / f"*_{rendering}.json"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one log for {model}/{rendering}, found {paths}")
    return json.loads(Path(paths[0]).read_text())


def episodes(model: str, rendering: str, condition: str = "unconstrained") -> list[dict]:
    idx = 0 if model == "random" else CONDITION_INDEX[condition]
    return load_log(model, rendering)["results"][idx]["episodes"]


def prompt_contexts(episode: dict, history_window: int = 5):
    """Yield (step, history) pairs, where history is the list of the most recent
    applied actions shown in the prompt at that step (same rule as the agents:
    only legally applied actions enter the history)."""
    applied: list[str] = []
    for step in episode["steps"]:
        yield step, applied[-history_window:]
        if step["action_taken"] is not None:
            applied.append(step["action_taken"])


def render_prompt(template: str, observation: str, valid_actions, history) -> str:
    """Rebuild the exact user prompt (mirrors agents.unconstrained.format_history)."""
    history_section = (
        f"Recent actions (avoid repeating): {', '.join(history)}\n\n" if history else ""
    )
    return template.format(
        observation=observation,
        history_section=history_section,
        valid_actions=", ".join(valid_actions),
    )
