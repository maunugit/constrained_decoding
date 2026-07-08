"""Analyze experiment logs: metrics, loop detection, decision quality, plots.

Usage:
    uv run python analyze.py                          # analyze most recent log
    uv run python analyze.py logs/experiment_xxx.json  # analyze specific log
    uv run python analyze.py --all                    # analyze all logs
"""

import argparse
import json
import math
import sys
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
from environment.solver import solve, SolverResult


# Registry of puzzles (mirrors run_experiment.py) for looking up optimal sequences from logs
PUZZLE_REGISTRY: dict[str, type[Puzzle]] = {
    "easy_linear_flat": EasyLinearFlatPuzzle,
    "easy_linear_param": EasyLinearParamPuzzle,
    "medium_branching_flat": MediumBranchingFlatPuzzle,
    "medium_branching_param": MediumBranchingParamPuzzle,
    "medium_backtracking_flat": MediumBacktrackingFlatPuzzle,
    "medium_backtracking_param": MediumBacktrackingParamPuzzle,
    "hard_planning_flat": HardPlanningFlatPuzzle,
}

# Cache solved puzzles so we don't re-solve for every episode
_solver_cache: dict[str, tuple[Puzzle, SolverResult]] = {}


def get_puzzle_and_solver(log_data: dict) -> tuple[Puzzle, SolverResult]:
    """Get puzzle instance and solver result for an experiment log."""
    puzzle_name = log_data.get("puzzle_name", "easy_linear_flat")
    if puzzle_name not in _solver_cache:
        puzzle_cls = PUZZLE_REGISTRY.get(puzzle_name)
        if puzzle_cls is None:
            print(f"  Warning: unknown puzzle '{puzzle_name}', falling back to easy_linear_flat")
            puzzle_cls = EasyLinearFlatPuzzle
        puzzle = puzzle_cls()
        _solver_cache[puzzle_name] = (puzzle, solve(puzzle))
    return _solver_cache[puzzle_name]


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
    logs = sorted(LOG_DIR.glob("experiment_*.json"))
    if not logs:
        print("No experiment logs found in logs/")
        sys.exit(1)
    return logs[-1]


# ---------------------------------------------------------------------------
# Primary metrics (per condition)
# ---------------------------------------------------------------------------

def primary_metrics(condition: dict) -> dict:
    """Parse failure rate, illegal action rate, success rate."""
    episodes = condition["episodes"]
    n = len(episodes)
    successes = sum(1 for e in episodes if e["success"])
    total_steps = sum(e["total_steps"] for e in episodes)
    total_parse = sum(e["parse_failures"] for e in episodes)
    total_illegal = sum(e["illegal_actions"] for e in episodes)

    return {
        "episodes": n,
        "success_rate": successes / n if n else 0,
        "parse_failure_rate": total_parse / total_steps if total_steps else 0,
        "illegal_action_rate": total_illegal / total_steps if total_steps else 0,
        "total_parse_failures": total_parse,
        "total_illegal_actions": total_illegal,
        "total_steps": total_steps,
    }


# ---------------------------------------------------------------------------
# Secondary metrics
# ---------------------------------------------------------------------------

def steps_to_completion(episodes: list[dict]) -> list[int]:
    """Return list of step counts for successful episodes."""
    return [e["total_steps"] for e in episodes if e["success"]]


def detect_loops(episode: dict, min_length: int = 2, min_repeats: int = 2) -> list[dict]:
    """Find repeated action subsequences within an episode.

    Looks for patterns of length `min_length` to `max_length` that repeat
    at least `min_repeats` times consecutively.
    """
    actions = [s["action_taken"] for s in episode["steps"] if s["action_taken"] is not None]
    loops_found = []
    max_length = len(actions) // min_repeats

    for length in range(min_length, max_length + 1):
        for start in range(len(actions) - length * min_repeats + 1):
            pattern = actions[start : start + length]
            repeats = 1
            pos = start + length
            while pos + length <= len(actions) and actions[pos : pos + length] == pattern:
                repeats += 1
                pos += length
            if repeats >= min_repeats:
                loops_found.append({
                    "pattern": pattern,
                    "length": length,
                    "repeats": repeats,
                    "start_step": start,
                })

    # Deduplicate: keep the longest pattern at each start position
    seen = set()
    unique = []
    for loop in sorted(loops_found, key=lambda x: -x["length"]):
        key = (loop["start_step"], loop["repeats"])
        if key not in seen:
            seen.add(key)
            unique.append(loop)
    return unique


def loop_summary(condition: dict) -> dict:
    """Aggregate loop stats across all episodes for a condition."""
    episodes_with_loops = 0
    total_loops = 0
    total_wasted_steps = 0  # steps spent in repeated patterns beyond first occurrence

    for episode in condition["episodes"]:
        loops = detect_loops(episode)
        if loops:
            episodes_with_loops += 1
            total_loops += len(loops)
            for loop in loops:
                # Steps wasted = (repeats - 1) * pattern_length
                total_wasted_steps += (loop["repeats"] - 1) * loop["length"]

    n = len(condition["episodes"])
    return {
        "episodes_with_loops": episodes_with_loops,
        "loop_rate": episodes_with_loops / n if n else 0,
        "total_loops_detected": total_loops,
        "total_wasted_steps": total_wasted_steps,
    }


def decision_quality(episode: dict, optimal_sequence: list[str]) -> dict:
    """Compare episode actions against the optimal sequence.

    Returns:
        optimal_match: fraction of actions matching the optimal sequence in order
        wasted_actions: actions that don't advance toward the goal
        efficiency: optimal_steps / actual_steps (1.0 = perfectly optimal)
    """
    optimal_steps = len(optimal_sequence)
    actions = [s["action_taken"] for s in episode["steps"] if s["action_taken"] is not None]

    # How many actions match the optimal sequence in order
    optimal_idx = 0
    matches = 0
    for action in actions:
        if optimal_idx < optimal_steps and action == optimal_sequence[optimal_idx]:
            matches += 1
            optimal_idx += 1

    # Actions that don't appear in the remaining optimal path = wasted
    wasted = len(actions) - matches

    actual_steps = len(actions)
    efficiency = optimal_steps / actual_steps if actual_steps > 0 else 0

    return {
        "actual_steps": actual_steps,
        "optimal_steps": optimal_steps,
        "optimal_actions_matched": matches,
        "wasted_actions": wasted,
        "efficiency": efficiency,
        "is_optimal": actions == optimal_sequence,
    }


def decision_quality_summary(condition: dict, optimal_sequence: list[str]) -> dict:
    """Aggregate decision quality across episodes."""
    qualities = [decision_quality(e, optimal_sequence) for e in condition["episodes"]]
    n = len(qualities)
    if n == 0:
        return {}

    optimal_count = sum(1 for q in qualities if q["is_optimal"])
    return {
        "optimal_episodes": optimal_count,
        "optimal_rate": optimal_count / n,
        "avg_efficiency": sum(q["efficiency"] for q in qualities) / n,
        "avg_wasted_actions": sum(q["wasted_actions"] for q in qualities) / n,
        "min_steps": min(q["actual_steps"] for q in qualities),
        "max_steps": max(q["actual_steps"] for q in qualities),
    }


# ---------------------------------------------------------------------------
# Solver-based metrics (regret, progress, recovery, first mistake, entropy)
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

    Returns dict with: regret_per_step, total_regret, progress_rate,
    first_mistake_step, recovery_steps, action_entropy.
    """
    states = replay_episode_states(episode, puzzle)

    # Compute distances for each state
    distances = []
    for state, _ in states:
        d = solver.get_distance(state)
        distances.append(d)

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

    # --- First mistake step ---
    # Step number where agent first deviates from optimal policy
    first_mistake = None
    for i in range(1, len(states)):
        state_before, _ = states[i - 1]
        _, action = states[i]
        optimal_action = solver.get_optimal_action(state_before)
        if action != optimal_action:
            first_mistake = i  # 1-indexed step number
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

    # --- Action entropy ---
    actions = [s["action_taken"] for s in episode["steps"] if s["action_taken"] is not None]
    entropy = _shannon_entropy(actions)

    return {
        "total_regret": total_regret,
        "avg_regret": avg_regret,
        "progress_rate": progress_rate,
        "first_mistake_step": first_mistake,
        "avg_recovery_steps": avg_recovery,
        "unrecovered_errors": unrecovered,
        "total_errors": len(recovery_counts),
        "action_entropy": entropy,
    }


def _shannon_entropy(actions: list[str]) -> float:
    """Compute Shannon entropy of the action frequency distribution."""
    if not actions:
        return 0.0
    counts = Counter(actions)
    n = len(actions)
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
    avg_entropy = sum(m["action_entropy"] for m in metrics) / n

    # First mistake: average across episodes (None = no mistake = perfect)
    mistake_steps = [m["first_mistake_step"] for m in metrics if m["first_mistake_step"] is not None]
    avg_first_mistake = sum(mistake_steps) / len(mistake_steps) if mistake_steps else None
    perfect_episodes = sum(1 for m in metrics if m["first_mistake_step"] is None)

    # Recovery
    recovery_vals = [m["avg_recovery_steps"] for m in metrics if m["avg_recovery_steps"] is not None]
    avg_recovery = sum(recovery_vals) / len(recovery_vals) if recovery_vals else None
    total_unrecovered = sum(m["unrecovered_errors"] for m in metrics)
    total_errors = sum(m["total_errors"] for m in metrics)

    return {
        "avg_total_regret": avg_total_regret,
        "avg_progress_rate": avg_progress_rate,
        "avg_first_mistake": avg_first_mistake,
        "perfect_episodes": perfect_episodes,
        "avg_recovery_steps": avg_recovery,
        "total_unrecovered_errors": total_unrecovered,
        "total_errors": total_errors,
        "avg_action_entropy": avg_entropy,
    }


# ---------------------------------------------------------------------------
# Determinism check
# ---------------------------------------------------------------------------

def check_determinism(condition: dict) -> dict:
    """Check if all episodes produced identical trajectories (expected for constrained agent)."""
    trajectories = []
    for episode in condition["episodes"]:
        actions = tuple(s["action_taken"] for s in episode["steps"] if s["action_taken"] is not None)
        trajectories.append(actions)

    unique = set(trajectories)
    return {
        "total_episodes": len(trajectories),
        "unique_trajectories": len(unique),
        "is_deterministic": len(unique) == 1,
        "trajectories": {str(t): trajectories.count(t) for t in unique},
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
    print(f"Model: {log_data.get('model', 'unknown')}")
    if "model_ctx" in log_data:
        print(f"Context length: {log_data['model_ctx']}")
    if "backend" in log_data:
        backend = log_data["backend"]
        backend_version = log_data.get("backend_version")
        print(f"Backend: {backend}{f' {backend_version}' if backend_version else ''}")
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

        # Primary metrics
        pm = primary_metrics(condition)
        print(f"\n  Primary Metrics:")
        print(f"    Success rate:        {pm['success_rate']:.0%}")
        print(f"    Parse failure rate:  {pm['parse_failure_rate']:.1%}  ({pm['total_parse_failures']} total)")
        print(f"    Illegal action rate: {pm['illegal_action_rate']:.1%}  ({pm['total_illegal_actions']} total)")

        # Decision quality
        dq = decision_quality_summary(condition, optimal_sequence)
        print(f"\n  Decision Quality:")
        print(f"    Optimal episodes:    {dq['optimal_episodes']}/{pm['episodes']} ({dq['optimal_rate']:.0%})")
        print(f"    Avg efficiency:      {dq['avg_efficiency']:.2f}  (1.0 = optimal)")
        print(f"    Avg wasted actions:  {dq['avg_wasted_actions']:.1f}")
        print(f"    Steps range:         {dq['min_steps']}–{dq['max_steps']}  (optimal: {optimal_steps})")

        # Solver-based metrics
        sm = solver_condition_summary(condition, puzzle, solver)
        print(f"\n  Solver-Based Metrics:")
        print(f"    Avg total regret:    {sm['avg_total_regret']:.1f}")
        print(f"    Avg progress rate:   {sm['avg_progress_rate']:.2f}  (1.0 = every step advances)")
        fm = sm['avg_first_mistake']
        print(f"    Avg first mistake:   {f'step {fm:.1f}' if fm is not None else 'none (all perfect)'}")
        print(f"    Perfect episodes:    {sm['perfect_episodes']}/{pm['episodes']}")
        rec = sm['avg_recovery_steps']
        print(f"    Avg recovery steps:  {f'{rec:.1f}' if rec is not None else 'N/A'}")
        print(f"    Unrecovered errors:  {sm['total_unrecovered_errors']}/{sm['total_errors']}")
        print(f"    Avg action entropy:  {sm['avg_action_entropy']:.2f} bits")

        # Loop detection
        ls = loop_summary(condition)
        print(f"\n  Loop Detection:")
        print(f"    Episodes with loops: {ls['episodes_with_loops']}/{pm['episodes']} ({ls['loop_rate']:.0%})")
        print(f"    Total loops found:   {ls['total_loops_detected']}")
        print(f"    Total wasted steps:  {ls['total_wasted_steps']}")

        # Determinism
        det = check_determinism(condition)
        print(f"\n  Determinism:")
        print(f"    Unique trajectories: {det['unique_trajectories']}/{det['total_episodes']}")
        print(f"    Deterministic:       {'yes' if det['is_deterministic'] else 'no'}")
        if det['unique_trajectories'] <= 5:
            for traj, count in det["trajectories"].items():
                print(f"      {count}x: {traj}")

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
        pm = primary_metrics(condition)
        dq = decision_quality_summary(condition, optimal_sequence)
        ls = loop_summary(condition)
        det = check_determinism(condition)
        row = {
            "agent": condition["agent_type"],
            "success_rate": pm["success_rate"],
            "parse_fail": pm["parse_failure_rate"],
            "illegal": pm["illegal_action_rate"],
            "avg_efficiency": dq["avg_efficiency"],
            "avg_wasted": dq["avg_wasted_actions"],
            "optimal_rate": dq["optimal_rate"],
            "loop_rate": ls["loop_rate"],
            "wasted_loop_steps": ls["total_wasted_steps"],
            "deterministic": det["is_deterministic"],
        }
        if puzzle is not None and solver is not None:
            sm = solver_condition_summary(condition, puzzle, solver)
            row.update({
                "avg_regret": sm["avg_total_regret"],
                "progress_rate": sm["avg_progress_rate"],
                "avg_first_mistake": sm["avg_first_mistake"],
                "avg_entropy": sm["avg_action_entropy"],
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
        ("Parse failure rate", "parse_fail", lambda v: f"{v:.1%}"),
        ("Illegal action rate", "illegal", lambda v: f"{v:.1%}"),
        ("Optimal rate", "optimal_rate", lambda v: f"{v:.0%}"),
        ("Avg efficiency", "avg_efficiency", lambda v: f"{v:.2f}"),
        ("Avg wasted actions", "avg_wasted", lambda v: f"{v:.1f}"),
        ("Avg total regret", "avg_regret", lambda v: f"{v:.1f}"),
        ("Avg progress rate", "progress_rate", lambda v: f"{v:.2f}"),
        ("Avg first mistake", "avg_first_mistake", lambda v: _fmt_optional(v, lambda x: f"step {x:.1f}")),
        ("Avg action entropy", "avg_entropy", lambda v: f"{v:.2f} bits"),
        ("Loop rate", "loop_rate", lambda v: f"{v:.0%}"),
        ("Wasted loop steps", "wasted_loop_steps", lambda v: f"{v}"),
        ("Deterministic", "deterministic", lambda v: "yes" if v else "no"),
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
    agent_names = [c["agent_type"] for c in conditions]
    palette = ["#e74c3c", "#2ecc71", "#3498db", "#f1c40f", "#9b59b6", "#1abc9c"]
    colors = [palette[i % len(palette)] for i in range(len(conditions))]

    # 1. Success rate bar chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Success rate
    ax = axes[0]
    pm_list = [primary_metrics(c) for c in conditions]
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

    # Efficiency
    ax = axes[2]
    dq_list = [decision_quality_summary(c, optimal_sequence) for c in conditions]
    ax.bar(agent_names, [dq["avg_efficiency"] for dq in dq_list], color=colors)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Efficiency (1.0 = optimal)")
    ax.set_title("Decision Efficiency")
    for i, dq in enumerate(dq_list):
        ax.text(i, dq["avg_efficiency"] + 0.02, f"{dq['avg_efficiency']:.2f}", ha="center")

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
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    if args.all:
        log_files = sorted(LOG_DIR.glob("experiment_*.json"))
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
            plot_dir = LOG_DIR / "plots" / log_path.stem
            optimal_seq = get_optimal_sequence(log_data)
            saved = generate_plots(log_data, plot_dir, optimal_seq)
            print(f"\n  Plots saved to: {plot_dir}/")
            for p in saved:
                print(f"    {p.name}")


if __name__ == "__main__":
    main()
