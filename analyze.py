"""Analyze experiment logs: metrics, loop detection, decision quality, plots.

Usage:
    uv run python analyze.py                          # analyze most recent log
    uv run python analyze.py logs/experiment_xxx.json  # analyze specific log
    uv run python analyze.py --manifest artifacts/final/run_manifest_xxx.json
    uv run python analyze.py --all                    # analyze all logs
"""

import argparse
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

from config import LOG_DIR
from environment.puzzle_base import Puzzle
from environment.puzzles.easy_linear import EasyLinearFlatPuzzle, EasyLinearParamPuzzle
from environment.puzzles.hard_planning import HardPlanningFlatPuzzle
from environment.puzzles.medium_branching import (
    MediumBranchingFlatPuzzle,
    MediumBranchingParamPuzzle,
)
from environment.puzzles.medium_backtracking import (
    MediumBacktrackingFlatPuzzle,
    MediumBacktrackingParamPuzzle,
)
from environment.puzzles.moderate_legality import (
    ModerateLegalityFlatPuzzle,
    ModerateLegalityParamPuzzle,
)
from environment.solver import solve, SolverResult
from environment.benchmark_snapshot import (
    SnapshotPuzzle,
    SnapshotSolver,
    build_puzzle_snapshot,
)
from agents.unconstrained import parse_action
from log_selection import latest_experiment_log, manifest_log_paths


# Registry of puzzles (mirrors run_experiment.py) for looking up optimal sequences from logs
PUZZLE_REGISTRY: dict[str, type[Puzzle]] = {
    "easy_linear_flat": EasyLinearFlatPuzzle,
    "easy_linear_param": EasyLinearParamPuzzle,
    "medium_branching_flat": MediumBranchingFlatPuzzle,
    "medium_branching_param": MediumBranchingParamPuzzle,
    "medium_backtracking_flat": MediumBacktrackingFlatPuzzle,
    "medium_backtracking_param": MediumBacktrackingParamPuzzle,
    "moderate_legality_flat": ModerateLegalityFlatPuzzle,
    "moderate_legality_param": ModerateLegalityParamPuzzle,
    "hard_planning_flat": HardPlanningFlatPuzzle,
}

# Cache solved puzzles so we don't re-solve for every episode
_solver_cache: dict[str, tuple] = {}
_warned_unversioned_puzzles: set[str] = set()


def get_puzzle_and_solver(log_data: dict) -> tuple:
    """Use a logged puzzle snapshot, or safely verify a legacy puzzle."""
    puzzle_name = log_data.get("puzzle_name")
    if not puzzle_name:
        raise ValueError("Experiment log does not identify its puzzle_name")

    snapshot = log_data.get("puzzle_snapshot")
    if isinstance(snapshot, dict):
        if snapshot.get("puzzle_name") != puzzle_name:
            raise ValueError("Log puzzle_name does not match its puzzle snapshot")
        top_level_fingerprint = log_data.get("puzzle_fingerprint_sha256")
        if (
            top_level_fingerprint
            and top_level_fingerprint != snapshot.get("fingerprint_sha256")
        ):
            raise ValueError("Log puzzle fingerprint does not match its snapshot")
        cache_key = f"snapshot:{snapshot.get('fingerprint_sha256')}"
        if cache_key not in _solver_cache:
            _solver_cache[cache_key] = (
                SnapshotPuzzle(snapshot),
                SnapshotSolver(snapshot),
            )
        return _solver_cache[cache_key]

    puzzle_cls = PUZZLE_REGISTRY.get(puzzle_name)
    if puzzle_cls is None:
        raise ValueError(
            f"Unknown puzzle {puzzle_name!r}; analysis will not substitute a "
            "different environment"
        )

    logged_fingerprint = log_data.get("puzzle_fingerprint_sha256")
    cache_key = f"current:{puzzle_name}:{logged_fingerprint or 'unversioned'}"
    if cache_key not in _solver_cache:
        puzzle = puzzle_cls()
        current_snapshot = build_puzzle_snapshot(puzzle)
        if logged_fingerprint and logged_fingerprint != current_snapshot["fingerprint_sha256"]:
            raise ValueError(
                f"Puzzle implementation for {puzzle_name!r} no longer matches "
                "the version recorded by this log"
            )
        if not logged_fingerprint and puzzle_name not in _warned_unversioned_puzzles:
            warnings.warn(
                f"Legacy log for {puzzle_name!r} has no puzzle snapshot or "
                "fingerprint; metrics depend on the current implementation and "
                "must be treated as exploratory.",
                stacklevel=2,
            )
            _warned_unversioned_puzzles.add(puzzle_name)
        _solver_cache[cache_key] = (puzzle, solve(puzzle))
    return _solver_cache[cache_key]


def get_optimal_sequence(log_data: dict) -> list[str]:
    """Get the optimal sequence for the puzzle used in an experiment log."""
    puzzle, _ = get_puzzle_and_solver(log_data)
    return puzzle.optimal_sequence


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_log(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def find_latest_log() -> Path:
    try:
        return latest_experiment_log(LOG_DIR)
    except FileNotFoundError:
        print("No experiment logs found in logs/")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Primary metrics (per condition)
# ---------------------------------------------------------------------------

def primary_metrics(condition: dict, action_space: list[str] | None = None) -> dict:
    """Compute exactness, parseability, legality, and success metrics.

    When ``action_space`` is provided, raw outputs are reclassified against
    the puzzle-wide language. This makes analysis of older logs use the fixed
    parseability/legality taxonomy even if they were originally recorded by
    the state-valid-only parser.
    """
    episodes = condition["episodes"]
    n = len(episodes)
    successes = sum(1 for e in episodes if e["success"])
    total_steps = sum(e["total_steps"] for e in episodes)

    if action_space is not None:
        total_exact = 0
        total_parseable = 0
        total_recoveries = 0
        total_parse = 0
        total_illegal = 0
        total_legal = 0

        for episode in episodes:
            for step in episode["steps"]:
                raw_output = step["raw_output"]
                parsed = parse_action(raw_output, action_space)
                was_exact = raw_output.strip() in action_space

                if was_exact:
                    total_exact += 1
                if parsed is None:
                    total_parse += 1
                else:
                    total_parseable += 1
                    if not was_exact:
                        total_recoveries += 1
                    if parsed in step["valid_actions"]:
                        total_legal += 1
                    else:
                        total_illegal += 1
    else:
        # Backward-compatible fallback for callers without puzzle context.
        total_exact = sum(e.get("exact_action_outputs", 0) for e in episodes)
        total_parseable = sum(
            e.get("parseable_actions", e["total_steps"] - e["parse_failures"])
            for e in episodes
        )
        total_recoveries = sum(e.get("parser_recoveries", 0) for e in episodes)
        total_parse = sum(e["parse_failures"] for e in episodes)
        total_illegal = sum(e["illegal_actions"] for e in episodes)
        total_legal = sum(
            e.get(
                "legal_actions",
                e["total_steps"] - e["parse_failures"] - e["illegal_actions"],
            )
            for e in episodes
        )

    return {
        "episodes": n,
        "success_rate": successes / n if n else 0,
        "exact_action_rate": total_exact / total_steps if total_steps else 0,
        "parseable_action_rate": total_parseable / total_steps if total_steps else 0,
        "parser_recovery_rate": total_recoveries / total_steps if total_steps else 0,
        "parse_failure_rate": total_parse / total_steps if total_steps else 0,
        "illegal_action_rate": total_illegal / total_steps if total_steps else 0,
        "legal_action_rate": total_legal / total_steps if total_steps else 0,
        "total_exact_action_outputs": total_exact,
        "total_parseable_actions": total_parseable,
        "total_parser_recoveries": total_recoveries,
        "total_parse_failures": total_parse,
        "total_illegal_actions": total_illegal,
        "total_legal_actions": total_legal,
        "total_steps": total_steps,
    }


# ---------------------------------------------------------------------------
# Secondary metrics
# ---------------------------------------------------------------------------

def steps_to_completion(episodes: list[dict]) -> list[int]:
    """Return list of step counts for successful episodes."""
    return [e["total_steps"] for e in episodes if e["success"]]


def _attempt_label(step: dict) -> str:
    """Return a stable label for every attempt, including invalid output."""
    parsed = step.get("parsed_action")
    if parsed is not None:
        return str(parsed)
    raw_output = str(step.get("raw_output", "")).strip().lower()
    return f"<raw:{raw_output}>"


def _state_attempt_key(step: dict) -> tuple:
    """Approximate the pre-action state and pair it with the attempted action.

    Observations plus the current valid-action set are logged for every step
    and jointly distinguish the benchmark states used here. The attempted
    action uses parsed output when available and raw output otherwise, so
    repeated illegal and unparseable attempts remain visible.
    """
    return (
        step.get("observation", ""),
        tuple(step.get("valid_actions", [])),
        _attempt_label(step),
    )


def detect_loops(episode: dict) -> list[dict]:
    """Return non-overlapping intervals of repeated state-attempt pairs.

    A step is loop-associated when the same deterministic state and attempted
    action occurred earlier in the episode. Consecutive repeated steps are
    merged into one interval. This detects one-action no-op/illegal loops and
    multi-state cycles without double-counting overlapping patterns.
    """
    seen: dict[tuple, int] = {}
    repeated_steps: list[tuple[int, int]] = []

    for step_number, step in enumerate(episode["steps"], start=1):
        key = _state_attempt_key(step)
        if key in seen:
            repeated_steps.append((step_number, seen[key]))
        else:
            seen[key] = step_number

    intervals: list[dict] = []
    for step_number, first_seen_step in repeated_steps:
        if intervals and step_number == intervals[-1]["end_step"] + 1:
            intervals[-1]["end_step"] = step_number
            intervals[-1]["length"] += 1
            intervals[-1]["first_seen_steps"].append(first_seen_step)
        else:
            intervals.append({
                "start_step": step_number,
                "end_step": step_number,
                "length": 1,
                "first_seen_steps": [first_seen_step],
            })

    return intervals


def loop_summary(condition: dict) -> dict:
    """Aggregate bounded repeated-state-attempt metrics across episodes."""
    episodes_with_loops = 0
    total_intervals = 0
    repeated_steps = 0
    total_attempts = 0

    for episode in condition["episodes"]:
        total_attempts += len(episode["steps"])
        loops = detect_loops(episode)
        if loops:
            episodes_with_loops += 1
            total_intervals += len(loops)
            repeated_steps += sum(loop["length"] for loop in loops)

    n = len(condition["episodes"])
    return {
        "episodes_with_loops": episodes_with_loops,
        "state_attempt_loop_rate": episodes_with_loops / n if n else 0,
        "total_loop_intervals": total_intervals,
        "repeated_state_attempt_steps": repeated_steps,
        "repeated_state_attempt_step_rate": (
            repeated_steps / total_attempts if total_attempts else 0
        ),
        # Backward-compatible aliases for callers of the earlier API.
        "loop_rate": episodes_with_loops / n if n else 0,
        "total_loops_detected": total_intervals,
        "total_wasted_steps": repeated_steps,
    }


def decision_quality(episode: dict, optimal_sequence: list[str]) -> dict:
    """Compute path efficiency without rewarding failed or invalid attempts."""
    optimal_steps = len(optimal_sequence)
    attempts = [step.get("action_taken") for step in episode["steps"]]
    total_steps = len(attempts)
    success = bool(episode["success"])
    invalid_attempts = sum(action is None for action in attempts)

    if success and total_steps < optimal_steps:
        raise ValueError(
            "Successful episode is shorter than the puzzle's solver-verified optimum"
        )

    # Efficiency is defined only when the goal was reached. Failed episodes
    # receive zero only in the explicitly named success-weighted measure.
    success_efficiency = optimal_steps / total_steps if success and total_steps else None
    success_weighted_efficiency = success_efficiency or 0.0
    excess_steps = total_steps - optimal_steps if success else None
    is_optimal = success and attempts == optimal_sequence

    return {
        "actual_steps": total_steps,
        "total_attempts": total_steps,
        "optimal_steps": optimal_steps,
        "invalid_attempts": invalid_attempts,
        "success_efficiency": success_efficiency,
        "success_weighted_efficiency": success_weighted_efficiency,
        "excess_steps_on_success": excess_steps,
        "is_optimal": is_optimal,
        # Backward-compatible aliases with corrected semantics.
        "efficiency": success_efficiency,
        "wasted_actions": excess_steps,
    }


def decision_quality_summary(condition: dict, optimal_sequence: list[str]) -> dict:
    """Aggregate decision quality across episodes."""
    qualities = [decision_quality(e, optimal_sequence) for e in condition["episodes"]]
    n = len(qualities)
    if n == 0:
        return {}

    optimal_count = sum(1 for q in qualities if q["is_optimal"])
    successful_efficiencies = [
        q["success_efficiency"]
        for q in qualities
        if q["success_efficiency"] is not None
    ]
    excess_steps = [
        q["excess_steps_on_success"]
        for q in qualities
        if q["excess_steps_on_success"] is not None
    ]
    avg_success_efficiency = (
        sum(successful_efficiencies) / len(successful_efficiencies)
        if successful_efficiencies
        else None
    )
    avg_excess_steps = (
        sum(excess_steps) / len(excess_steps) if excess_steps else None
    )
    return {
        "optimal_episodes": optimal_count,
        "optimal_rate": optimal_count / n,
        "avg_success_efficiency": avg_success_efficiency,
        "success_weighted_efficiency": (
            sum(q["success_weighted_efficiency"] for q in qualities) / n
        ),
        "avg_excess_steps_on_success": avg_excess_steps,
        "total_invalid_attempts": sum(q["invalid_attempts"] for q in qualities),
        "min_steps": min(q["actual_steps"] for q in qualities),
        "max_steps": max(q["actual_steps"] for q in qualities),
        # Backward-compatible aliases with corrected, success-conditioned semantics.
        "avg_efficiency": avg_success_efficiency,
        "avg_wasted_actions": avg_excess_steps,
    }


# ---------------------------------------------------------------------------
# Solver-based metrics (regret, progress, recovery, distance, attempt diversity)
# ---------------------------------------------------------------------------

def replay_episode_states(episode: dict, puzzle: Puzzle) -> list:
    """Replay an episode through the puzzle to reconstruct the sequence of states.

    Returns a list of (state, action_taken) tuples for each step.
    action_taken is None for parse failures / illegal actions.
    The list includes the initial state before any action.
    """
    state = puzzle.create_initial_state()
    states = [(state, None)]  # initial state, no action yet

    for step in episode["steps"]:
        action = step["action_taken"]
        if action is not None:
            state, _, _ = puzzle.step(state, action)
        states.append((state, action))

    return states


def solver_episode_metrics(episode: dict, puzzle: Puzzle, solver: SolverResult) -> dict:
    """Compute solver-based metrics for a single episode.

    Includes regret, progress, first suboptimal step, recovery, final/best
    distance to goal, and within-trajectory attempt diversity.
    """
    states = replay_episode_states(episode, puzzle)

    # Compute distances for each state
    distances = []
    for state, _ in states:
        d = solver.get_distance(state)
        distances.append(d)

    known_distances = [d for d in distances if d is not None]
    initial_distance = distances[0]
    final_distance = distances[-1]
    best_distance = min(known_distances) if known_distances else None
    final_distance_reduction = (
        initial_distance - final_distance
        if initial_distance is not None and final_distance is not None
        else None
    )
    best_distance_reduction = (
        initial_distance - best_distance
        if initial_distance is not None and best_distance is not None
        else None
    )

    # --- Regret ---
    # Per-step regret: how much further from goal did this action put us
    # compared to the optimal action?
    # regret = distance_after - (distance_before - 1)
    # 0 = optimal, positive = suboptimal, can be > 1 for very bad actions
    regrets = []
    for i in range(1, len(states)):
        _, action = states[i]
        d_before = distances[i - 1]
        d_after = distances[i]
        if d_before is not None and d_after is not None:
            if action is not None:
                # Agent took an action: regret = actual - best possible
                regret = d_after - (d_before - 1)
            else:
                # Parse failure / illegal: state didn't change, wasted a step
                # Regret = 1 (lost one step of progress)
                regret = 1
            regrets.append(regret)

    total_regret = sum(regrets)
    avg_regret = total_regret / len(regrets) if regrets else 0

    # --- Progress rate ---
    # Fraction of steps where distance decreased (agent moved closer to goal)
    progress_steps = 0
    total_counted = 0
    for i in range(1, len(states)):
        d_before = distances[i - 1]
        d_after = distances[i]
        if d_before is not None and d_after is not None:
            total_counted += 1
            if d_after < d_before:
                progress_steps += 1
    progress_rate = progress_steps / total_counted if total_counted else 0

    # --- First suboptimal step ---
    # Step number where agent first deviates from optimal policy
    first_suboptimal = None
    for i in range(1, len(states)):
        state_before, _ = states[i - 1]
        _, action = states[i]
        optimal_action = solver.get_optimal_action(state_before)
        if action != optimal_action:
            first_suboptimal = i  # 1-indexed step number
            break

    # --- Recovery from errors ---
    # After each suboptimal action, how many steps to reach a state with
    # same-or-better distance? Average across all errors.
    recovery_counts = []
    i = 1
    while i < len(states):
        _, action = states[i]
        d_before = distances[i - 1]
        d_after = distances[i]

        if d_before is not None and d_after is not None:
            state_before, _ = states[i - 1]
            optimal_action = solver.get_optimal_action(state_before)
            if action != optimal_action and not puzzle.is_goal(state_before):
                # This was a mistake. Count steps to recover.
                target_dist = d_before - 1  # where optimal would have put us
                recovered = False
                for j in range(i + 1, len(states)):
                    if distances[j] is not None and distances[j] <= target_dist:
                        recovery_counts.append(j - i)
                        recovered = True
                        break
                if not recovered:
                    recovery_counts.append(None)  # never recovered
        i += 1

    recovered_counts = [r for r in recovery_counts if r is not None]
    avg_recovery = sum(recovered_counts) / len(recovered_counts) if recovered_counts else None
    unrecovered = sum(1 for r in recovery_counts if r is None)

    # --- Within-trajectory attempt entropy ---
    # This measures how varied one trajectory's attempts are. It is not an
    # estimate of stochastic policy entropy across repeated state decisions.
    attempts = [_attempt_label(step) for step in episode["steps"]]
    attempt_entropy = _shannon_entropy(attempts)

    return {
        "total_regret": total_regret,
        "avg_regret": avg_regret,
        "progress_rate": progress_rate,
        "initial_distance": initial_distance,
        "final_distance": final_distance,
        "best_distance": best_distance,
        "final_distance_reduction": final_distance_reduction,
        "best_distance_reduction": best_distance_reduction,
        "first_suboptimal_step": first_suboptimal,
        "is_policy_perfect": bool(episode["success"]) and first_suboptimal is None,
        "avg_recovery_steps": avg_recovery,
        "unrecovered_errors": unrecovered,
        "total_errors": len(recovery_counts),
        "attempt_entropy": attempt_entropy,
        # Backward-compatible aliases with clarified semantics.
        "first_mistake_step": first_suboptimal,
        "action_entropy": attempt_entropy,
    }


def _shannon_entropy(attempts: list[str]) -> float:
    """Compute Shannon entropy of labels within one attempt sequence."""
    if not attempts:
        return 0.0
    counts = Counter(attempts)
    n = len(attempts)
    entropy = 0.0
    for count in counts.values():
        p = count / n
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def solver_condition_summary(condition: dict, puzzle: Puzzle, solver: SolverResult) -> dict:
    """Aggregate solver-based metrics across all episodes in a condition."""
    metrics = [solver_episode_metrics(ep, puzzle, solver) for ep in condition["episodes"]]
    n = len(metrics)
    if n == 0:
        return {}

    avg_total_regret = sum(m["total_regret"] for m in metrics) / n
    avg_progress_rate = sum(m["progress_rate"] for m in metrics) / n
    avg_attempt_entropy = sum(m["attempt_entropy"] for m in metrics) / n

    def _avg_optional(key: str) -> float | None:
        values = [m[key] for m in metrics if m[key] is not None]
        return sum(values) / len(values) if values else None

    # First mistake: average across episodes (None = no mistake = perfect)
    suboptimal_steps = [
        m["first_suboptimal_step"]
        for m in metrics
        if m["first_suboptimal_step"] is not None
    ]
    avg_first_suboptimal = (
        sum(suboptimal_steps) / len(suboptimal_steps) if suboptimal_steps else None
    )
    perfect_episodes = sum(1 for m in metrics if m["is_policy_perfect"])

    # Recovery
    recovery_vals = [m["avg_recovery_steps"] for m in metrics if m["avg_recovery_steps"] is not None]
    avg_recovery = sum(recovery_vals) / len(recovery_vals) if recovery_vals else None
    total_unrecovered = sum(m["unrecovered_errors"] for m in metrics)
    total_errors = sum(m["total_errors"] for m in metrics)

    return {
        "avg_total_regret": avg_total_regret,
        "avg_progress_rate": avg_progress_rate,
        "avg_initial_distance": _avg_optional("initial_distance"),
        "avg_final_distance": _avg_optional("final_distance"),
        "avg_best_distance": _avg_optional("best_distance"),
        "avg_final_distance_reduction": _avg_optional("final_distance_reduction"),
        "avg_best_distance_reduction": _avg_optional("best_distance_reduction"),
        "avg_first_suboptimal_step": avg_first_suboptimal,
        "perfect_episodes": perfect_episodes,
        "avg_recovery_steps": avg_recovery,
        "total_unrecovered_errors": total_unrecovered,
        "total_errors": total_errors,
        "avg_attempt_entropy": avg_attempt_entropy,
        # Backward-compatible aliases with clarified semantics.
        "avg_first_mistake": avg_first_suboptimal,
        "avg_action_entropy": avg_attempt_entropy,
    }


# ---------------------------------------------------------------------------
# Full-attempt trajectory diversity
# ---------------------------------------------------------------------------

def check_determinism(condition: dict) -> dict:
    """Measure diversity of full attempt trajectories across episodes.

    Raw output, parsed output, and applied action are retained for every step,
    so invalid attempts and their positions affect trajectory identity.
    """
    trajectories = []
    for episode in condition["episodes"]:
        attempts = tuple(
            (
                step.get("raw_output"),
                step.get("parsed_action"),
                step.get("action_taken"),
            )
            for step in episode["steps"]
        )
        trajectories.append(attempts)

    unique = set(trajectories)
    all_identical = len(unique) == 1 if len(trajectories) >= 2 else None
    return {
        "total_episodes": len(trajectories),
        "unique_attempt_trajectories": len(unique),
        "all_attempt_trajectories_identical": all_identical,
        "trajectories": {str(t): trajectories.count(t) for t in unique},
        # Backward-compatible aliases with corrected full-attempt semantics.
        "unique_trajectories": len(unique),
        "is_deterministic": all_identical,
    }


# ---------------------------------------------------------------------------
# Action frequency
# ---------------------------------------------------------------------------

def action_frequency(condition: dict) -> Counter:
    """Count how often each action was taken across all episodes."""
    counts: Counter = Counter()
    for episode in condition["episodes"]:
        for step in episode["steps"]:
            if step["action_taken"] is not None:
                counts[step["action_taken"]] += 1
    return counts


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_analysis(log_data: dict) -> None:
    """Print full analysis to terminal."""
    optimal_sequence = get_optimal_sequence(log_data)
    optimal_steps = len(optimal_sequence)
    puzzle_name = log_data.get("puzzle_name", "easy_linear_flat")
    puzzle, solver = get_puzzle_and_solver(log_data)

    print(f"\nExperiment: {log_data['timestamp']}")
    print(f"Puzzle: {puzzle_name} ({len(solver.state_map)} reachable states, {optimal_steps} optimal steps)")
    print(f"Benchmark family: {log_data.get('benchmark_family', 'unknown')}")
    print(f"Action representation: {log_data.get('action_representation', 'unknown')}")
    print(f"Constraint type: {log_data.get('constraint_type', 'unknown')}")
    if log_data.get("constraint_design"):
        print(f"Constraint design: {log_data['constraint_design']}")
    print(f"Model: {log_data.get('model', 'unknown')}")
    if "model_ctx" in log_data:
        print(f"Context length: {log_data['model_ctx']}")
    if "backend" in log_data:
        backend = log_data["backend"]
        backend_version = log_data.get("backend_version")
        print(f"Backend: {backend}{f' {backend_version}' if backend_version else ''}")
    generation = log_data.get("generation")
    if isinstance(generation, dict):
        generation_version = generation.get("version")
        if generation_version:
            print(f"Generation config: {generation_version}")
        sampling_parts = [
            f"temperature={generation[key]}"
            for key in ("temperature",)
            if key in generation
        ]
        sampling_parts.extend(
            f"{key}={generation[key]}"
            for key in ("top_p", "top_k", "min_p", "max_tokens")
            if key in generation
        )
        if sampling_parts:
            print(f"Sampling: {', '.join(sampling_parts)}")
    if log_data.get("model_seed") is not None:
        print(f"Model base seed: {log_data['model_seed']}")
    hardware = log_data.get("hardware")
    if isinstance(hardware, dict):
        note = hardware.get("note")
        platform_name = hardware.get("platform")
        machine = hardware.get("machine")
        hardware_parts = [part for part in (note, platform_name, machine) if part]
        if hardware_parts:
            print(f"Hardware: {' | '.join(hardware_parts)}")
    print(f"Episodes per condition: {log_data['episodes_per_condition']}")
    print(f"Max steps: {log_data['max_steps']}")

    for condition in log_data["results"]:
        agent = condition["agent_type"]
        print(f"\n{'='*60}")
        print(f"  {agent.upper()}")
        print(f"{'='*60}")
        if condition.get("constraint_scope"):
            print(f"  Constraint scope: {condition['constraint_scope']}")
        if "guarantees_exact_parseability" in condition:
            print(
                "  Guaranteed exact parseability: "
                f"{condition['guarantees_exact_parseability']}"
            )
        if "guarantees_state_legality" in condition:
            print(
                "  Guaranteed state legality: "
                f"{condition['guarantees_state_legality']}"
            )

        # Primary metrics
        pm = primary_metrics(condition, puzzle.get_action_space())
        print(f"\n  Primary Metrics:")
        print(f"    Success rate:        {pm['success_rate']:.0%}")
        print(f"    Exact action rate:   {pm['exact_action_rate']:.1%}")
        print(f"    Parseable rate:      {pm['parseable_action_rate']:.1%}")
        print(f"    Parser recovery:     {pm['parser_recovery_rate']:.1%}")
        print(f"    Parse failure rate:  {pm['parse_failure_rate']:.1%}  ({pm['total_parse_failures']} total)")
        print(f"    Illegal action rate: {pm['illegal_action_rate']:.1%}  ({pm['total_illegal_actions']} total)")
        print(f"    Legal action rate:   {pm['legal_action_rate']:.1%}")

        # Decision quality
        dq = decision_quality_summary(condition, optimal_sequence)
        print(f"\n  Decision Quality:")
        print(f"    Optimal episodes:    {dq['optimal_episodes']}/{pm['episodes']} ({dq['optimal_rate']:.0%})")
        success_efficiency = dq["avg_success_efficiency"]
        print(
            "    Efficiency (success): "
            + (f"{success_efficiency:.2f}" if success_efficiency is not None else "N/A")
        )
        print(f"    Success-weighted eff:{dq['success_weighted_efficiency']:6.2f}")
        excess_steps = dq["avg_excess_steps_on_success"]
        print(
            "    Excess steps (success): "
            + (f"{excess_steps:.1f}" if excess_steps is not None else "N/A")
        )
        print(f"    Invalid attempts:    {dq['total_invalid_attempts']}")
        print(f"    Steps range:         {dq['min_steps']}–{dq['max_steps']}  (optimal: {optimal_steps})")

        # Solver-based metrics
        sm = solver_condition_summary(condition, puzzle, solver)
        print(f"\n  Solver-Based Metrics:")
        print(f"    Avg total regret:    {sm['avg_total_regret']:.1f}")
        print(f"    Avg progress rate:   {sm['avg_progress_rate']:.2f}  (1.0 = every step advances)")
        print(f"    Avg final distance:  {sm['avg_final_distance']:.1f}")
        print(f"    Avg best distance:   {sm['avg_best_distance']:.1f}")
        fs = sm['avg_first_suboptimal_step']
        print(f"    First suboptimal:    {f'step {fs:.1f}' if fs is not None else 'none observed'}")
        print(f"    Perfect episodes:    {sm['perfect_episodes']}/{pm['episodes']}")
        rec = sm['avg_recovery_steps']
        print(f"    Avg recovery steps:  {f'{rec:.1f}' if rec is not None else 'N/A'}")
        print(f"    Unrecovered errors:  {sm['total_unrecovered_errors']}/{sm['total_errors']}")
        print(f"    Attempt diversity:   {sm['avg_attempt_entropy']:.2f} bits")

        # Loop detection
        ls = loop_summary(condition)
        print(f"\n  Loop Detection:")
        print(f"    Episodes with loops: {ls['episodes_with_loops']}/{pm['episodes']} ({ls['state_attempt_loop_rate']:.0%})")
        print(f"    Loop intervals:      {ls['total_loop_intervals']}")
        print(f"    Repeated pair steps: {ls['repeated_state_attempt_steps']}")
        print(f"    Repeated-step rate:  {ls['repeated_state_attempt_step_rate']:.1%}")

        # Determinism
        det = check_determinism(condition)
        print(f"\n  Full-Attempt Trajectory Diversity:")
        print(f"    Unique trajectories: {det['unique_attempt_trajectories']}/{det['total_episodes']}")
        identical = det["all_attempt_trajectories_identical"]
        identical_label = "N/A" if identical is None else ("yes" if identical else "no")
        print(f"    All identical:       {identical_label}")
        if det['unique_attempt_trajectories'] <= 5:
            for traj, count in det["trajectories"].items():
                display = traj if len(traj) <= 240 else traj[:237] + "..."
                print(f"      {count}x: {display}")

        # Action frequency
        freq = action_frequency(condition)
        print(f"\n  Action Frequency:")
        for action, count in freq.most_common():
            print(f"    {action:<20s} {count:4d}")

    # Comparison table
    print_comparison(log_data["results"], optimal_sequence, puzzle, solver)


def print_comparison(results: list[dict], optimal_sequence: list[str],
                     puzzle: Puzzle | None = None, solver: SolverResult | None = None) -> None:
    """Print side-by-side comparison."""
    print(f"\n{'='*60}")
    print("  COMPARISON")
    print(f"{'='*60}")

    rows = []
    for condition in results:
        action_space = puzzle.get_action_space() if puzzle is not None else None
        pm = primary_metrics(condition, action_space)
        dq = decision_quality_summary(condition, optimal_sequence)
        ls = loop_summary(condition)
        det = check_determinism(condition)
        row = {
            "agent": condition["agent_type"],
            "success_rate": pm["success_rate"],
            "exact_action": pm["exact_action_rate"],
            "parseable": pm["parseable_action_rate"],
            "parse_fail": pm["parse_failure_rate"],
            "illegal": pm["illegal_action_rate"],
            "legal": pm["legal_action_rate"],
            "success_efficiency": dq["avg_success_efficiency"],
            "success_weighted_efficiency": dq["success_weighted_efficiency"],
            "avg_excess_steps": dq["avg_excess_steps_on_success"],
            "optimal_rate": dq["optimal_rate"],
            "loop_rate": ls["state_attempt_loop_rate"],
            "repeated_pair_steps": ls["repeated_state_attempt_steps"],
            "identical_trajectories": det["all_attempt_trajectories_identical"],
        }
        if puzzle is not None and solver is not None:
            sm = solver_condition_summary(condition, puzzle, solver)
            row.update({
                "avg_regret": sm["avg_total_regret"],
                "progress_rate": sm["avg_progress_rate"],
                "final_distance": sm["avg_final_distance"],
                "best_distance": sm["avg_best_distance"],
                "avg_first_suboptimal": sm["avg_first_suboptimal_step"],
                "avg_attempt_entropy": sm["avg_attempt_entropy"],
            })
        rows.append(row)

    col_w = 24
    val_w = 16

    # Header
    print(f"\n  {'Metric':<{col_w}}", end="")
    for r in rows:
        print(f"{r['agent']:>{val_w}}", end="")
    print()
    print(f"  {'-'*(col_w + val_w * len(rows))}")

    def _fmt_optional(v, fmt_str):
        return "N/A" if v is None else fmt_str(v)

    metrics = [
        ("Success rate", "success_rate", lambda v: f"{v:.0%}"),
        ("Exact action rate", "exact_action", lambda v: f"{v:.1%}"),
        ("Parseable action rate", "parseable", lambda v: f"{v:.1%}"),
        ("Parse failure rate", "parse_fail", lambda v: f"{v:.1%}"),
        ("Illegal action rate", "illegal", lambda v: f"{v:.1%}"),
        ("Legal action rate", "legal", lambda v: f"{v:.1%}"),
        ("Optimal rate", "optimal_rate", lambda v: f"{v:.0%}"),
        ("Efficiency (success)", "success_efficiency", lambda v: _fmt_optional(v, lambda x: f"{x:.2f}")),
        ("Success-weighted eff.", "success_weighted_efficiency", lambda v: f"{v:.2f}"),
        ("Excess steps (success)", "avg_excess_steps", lambda v: _fmt_optional(v, lambda x: f"{x:.1f}")),
        ("Avg total regret", "avg_regret", lambda v: f"{v:.1f}"),
        ("Avg progress rate", "progress_rate", lambda v: f"{v:.2f}"),
        ("Avg final distance", "final_distance", lambda v: f"{v:.1f}"),
        ("Avg best distance", "best_distance", lambda v: f"{v:.1f}"),
        ("First suboptimal", "avg_first_suboptimal", lambda v: _fmt_optional(v, lambda x: f"step {x:.1f}")),
        ("Attempt diversity", "avg_attempt_entropy", lambda v: f"{v:.2f} bits"),
        ("State-attempt loop rate", "loop_rate", lambda v: f"{v:.0%}"),
        ("Repeated pair steps", "repeated_pair_steps", lambda v: f"{v}"),
        ("All trajectories same", "identical_trajectories", lambda v: _fmt_optional(v, lambda x: "yes" if x else "no")),
    ]

    for label, key, fmt in metrics:
        if key not in rows[0]:
            continue  # skip solver metrics if not computed
        print(f"  {label:<{col_w}}", end="")
        for r in rows:
            print(f"{fmt(r[key]):>{val_w}}", end="")
        print()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def generate_plots(log_data: dict, output_dir: Path, optimal_sequence: list[str]) -> list[Path]:
    """Generate comparison plots and save to output_dir."""
    import matplotlib

    matplotlib.use("Agg")  # non-interactive backend for saving plots
    import matplotlib.pyplot as plt

    optimal_steps = len(optimal_sequence)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    conditions = log_data["results"]
    puzzle, _solver = get_puzzle_and_solver(log_data)
    action_space = puzzle.get_action_space()
    agent_names = [c["agent_type"] for c in conditions]
    palette = ["#e74c3c", "#2ecc71", "#3498db", "#f1c40f", "#9b59b6", "#1abc9c"]
    colors = [palette[i % len(palette)] for i in range(len(conditions))]

    # 1. Success rate bar chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Success rate
    ax = axes[0]
    pm_list = [primary_metrics(c, action_space) for c in conditions]
    ax.bar(agent_names, [pm["success_rate"] for pm in pm_list], color=colors)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Rate")
    ax.set_title("Success Rate")
    for i, pm in enumerate(pm_list):
        ax.text(i, pm["success_rate"] + 0.02, f"{pm['success_rate']:.0%}", ha="center")

    # Parse failure + illegal action rates
    ax = axes[1]
    x = range(len(agent_names))
    width = 0.35
    parse_rates = [pm["parse_failure_rate"] for pm in pm_list]
    illegal_rates = [pm["illegal_action_rate"] for pm in pm_list]
    bars1 = ax.bar([i - width / 2 for i in x], parse_rates, width, label="Parse failures", color="#e67e22")
    bars2 = ax.bar([i + width / 2 for i in x], illegal_rates, width, label="Illegal actions", color="#9b59b6")
    ax.set_xticks(list(x))
    ax.set_xticklabels(agent_names)
    ax.set_ylabel("Rate")
    ax.set_title("Error Rates")
    ax.legend()

    # Success-weighted efficiency (failed episodes contribute zero)
    ax = axes[2]
    dq_list = [decision_quality_summary(c, optimal_sequence) for c in conditions]
    efficiency_values = [dq["success_weighted_efficiency"] for dq in dq_list]
    ax.bar(agent_names, efficiency_values, color=colors)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Success-weighted efficiency")
    ax.set_title("Success and Path Efficiency")
    for i, dq in enumerate(dq_list):
        value = dq["success_weighted_efficiency"]
        ax.text(i, value + 0.02, f"{value:.2f}", ha="center")

    plt.tight_layout()
    path = output_dir / "comparison_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 2. Steps distribution per condition
    fig, axes = plt.subplots(1, len(conditions), figsize=(5 * len(conditions), 4), squeeze=False)
    for i, condition in enumerate(conditions):
        ax = axes[0][i]
        step_counts = [e["total_steps"] for e in condition["episodes"]]
        ax.hist(step_counts, bins=range(1, max(step_counts) + 2), color=colors[i], edgecolor="white", alpha=0.8)
        ax.axvline(optimal_steps, color="black", linestyle="--", linewidth=1, label=f"Optimal ({optimal_steps})")
        ax.set_xlabel("Steps")
        ax.set_ylabel("Episodes")
        ax.set_title(f"{condition['agent_type']} — Steps Distribution")
        ax.legend()

    plt.tight_layout()
    path = output_dir / "steps_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 3. Action frequency comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    all_actions = sorted(set().union(*(action_frequency(c).keys() for c in conditions)))
    x = range(len(all_actions))
    width = 0.8 / len(conditions)
    for i, condition in enumerate(conditions):
        freq = action_frequency(condition)
        counts = [freq.get(a, 0) for a in all_actions]
        offset = (i - len(conditions) / 2 + 0.5) * width
        ax.bar([xi + offset for xi in x], counts, width, label=condition["agent_type"], color=colors[i])

    ax.set_xticks(list(x))
    ax.set_xticklabels(all_actions, rotation=45, ha="right")
    ax.set_ylabel("Total count")
    ax.set_title("Action Frequency by Agent Type")
    ax.legend()
    plt.tight_layout()
    path = output_dir / "action_frequency.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    return saved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze experiment logs")
    parser.add_argument("log_file", nargs="?", help="Path to experiment JSON log (default: most recent)")
    parser.add_argument("--all", action="store_true", help="Analyze all logs")
    parser.add_argument("--manifest", type=Path, help="Analyze exactly the logs selected by a run manifest")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    if args.manifest and (args.all or args.log_file):
        parser.error("--manifest cannot be combined with --all or a log path")

    if args.manifest:
        _manifest, log_files = manifest_log_paths(args.manifest)
    elif args.all:
        log_files = sorted(LOG_DIR.rglob("experiment_*.json"))
        if not log_files:
            print("No experiment logs found.")
            sys.exit(1)
    elif args.log_file:
        log_files = [Path(args.log_file)]
    else:
        log_files = [find_latest_log()]

    for log_path in log_files:
        print(f"\nAnalyzing: {log_path}")
        log_data = load_log(log_path)
        print_analysis(log_data)

        if not args.no_plots:
            plot_dir = log_path.parent / "plots" / log_path.stem
            optimal_seq = get_optimal_sequence(log_data)
            saved = generate_plots(log_data, plot_dir, optimal_seq)
            print(f"\n  Plots saved to: {plot_dir}/")
            for p in saved:
                print(f"    {p.name}")


if __name__ == "__main__":
    main()
