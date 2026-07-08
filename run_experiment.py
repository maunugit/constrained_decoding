"""Experiment runner: runs N episodes for both constrained and unconstrained agents."""

import argparse
import json
import os
import platform
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

from llama_cpp import Llama

from agents.constrained import (
    ConstrainedAgent,
    ConstrainedRegexAgent,
)
from agents.random_agent import RandomAgent
from agents.unconstrained import (
    HISTORY_WINDOW,
    PARSER_VERSION,
    PROMPT_TEMPLATE,
    PROMPT_VERSION,
    UnconstrainedAgent,
)
from agents.game_loop import run_episode, EpisodeResult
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
from config import MODEL_REPO, MODEL_FILE, MODEL_CTX, MAX_STEPS_PER_EPISODE, LOG_DIR


# Registry of available puzzles
PUZZLE_REGISTRY: dict[str, type[Puzzle]] = {
    "easy_linear_flat": EasyLinearFlatPuzzle,
    "easy_linear_param": EasyLinearParamPuzzle,
    "medium_branching_flat": MediumBranchingFlatPuzzle,
    "medium_branching_param": MediumBranchingParamPuzzle,
    "medium_backtracking_flat": MediumBacktrackingFlatPuzzle,
    "medium_backtracking_param": MediumBacktrackingParamPuzzle,
    "hard_planning_flat": HardPlanningFlatPuzzle,
}


def package_version(package_name: str) -> str | None:
    """Return an installed package version, or None if it cannot be found."""
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def benchmark_metadata(puzzle: Puzzle) -> dict:
    """Derive benchmark family metadata from standardized puzzle names."""
    if puzzle.name.endswith("_param"):
        action_representation = "parameterized"
        benchmark_family = puzzle.name.removesuffix("_param")
    elif puzzle.name.endswith("_flat"):
        action_representation = "flat"
        benchmark_family = puzzle.name.removesuffix("_flat")
    else:
        action_representation = "unknown"
        benchmark_family = puzzle.name

    benchmark_role = "stress_test" if benchmark_family == "hard_planning" else "core"
    return {
        "benchmark_family": benchmark_family,
        "benchmark_role": benchmark_role,
        "action_representation": action_representation,
    }


def prompt_metadata() -> dict:
    """Return prompt/parser metadata that should be stored with every experiment."""
    return {
        "prompt_version": PROMPT_VERSION,
        "prompt_template": PROMPT_TEMPLATE,
        "history_window": HISTORY_WINDOW,
        "parser_version": PARSER_VERSION,
        "parser_strategy": [
            "exact_match",
            "case_insensitive_match",
            "normalized_filler_word_match",
            "longest_first_substring_match",
        ],
    }


def runtime_metadata(hardware_note: str | None) -> dict:
    """Collect reproducibility metadata for the model/backend runtime."""
    note = hardware_note or os.getenv("EXPERIMENT_HARDWARE_NOTE", "")
    return {
        "model_repo": MODEL_REPO,
        "model_file": MODEL_FILE,
        "model_ctx": MODEL_CTX,
        "model": f"{MODEL_REPO}/{MODEL_FILE}",
        "backend": "llama-cpp-python",
        "backend_version": package_version("llama-cpp-python"),
        "uses_prompt": True,
        "generation": {
            "adapter": "outlines.from_llamacpp",
            "temperature": None,
            "max_tokens": None,
            "llama_cpp": {
                "n_ctx": MODEL_CTX,
                "n_gpu_layers": -1,
                "verbose": False,
            },
        },
        "hardware": {
            "note": note,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
    }


def random_runtime_metadata(hardware_note: str | None) -> dict:
    """Collect metadata for the non-LLM random valid-action baseline."""
    note = hardware_note or os.getenv("EXPERIMENT_HARDWARE_NOTE", "")
    return {
        "model_repo": None,
        "model_file": None,
        "model_ctx": None,
        "model": "none",
        "backend": "python-random",
        "backend_version": platform.python_version(),
        "uses_prompt": False,
        "generation": {
            "sampling": "uniform_random_valid_action",
        },
        "hardware": {
            "note": note,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
    }


def compute_summary(episodes: list[EpisodeResult]) -> dict:
    """Compute summary statistics across episodes."""
    n = len(episodes)
    if n == 0:
        return {}

    successes = sum(1 for e in episodes if e.success)
    total_steps = [len(e.steps) for e in episodes]
    total_parse_failures = sum(e.parse_failures for e in episodes)
    total_illegal = sum(e.illegal_actions for e in episodes)
    total_actions = sum(len(e.steps) for e in episodes)

    # Steps to completion (only for successful episodes)
    successful_steps = [len(e.steps) for e in episodes if e.success]

    # Unique actions per episode (to detect looping)
    unique_action_ratios = []
    for e in episodes:
        actions = [s.action_taken for s in e.steps if s.action_taken is not None]
        if actions:
            unique_action_ratios.append(len(set(actions)) / len(actions))

    return {
        "episodes": n,
        "success_rate": successes / n,
        "successes": successes,
        "parse_failure_rate": total_parse_failures / total_actions if total_actions else 0,
        "total_parse_failures": total_parse_failures,
        "illegal_action_rate": total_illegal / total_actions if total_actions else 0,
        "total_illegal_actions": total_illegal,
        "avg_steps": sum(total_steps) / n,
        "min_steps": min(total_steps),
        "max_steps": max(total_steps),
        "avg_steps_to_completion": (
            sum(successful_steps) / len(successful_steps) if successful_steps else None
        ),
        "avg_unique_action_ratio": (
            sum(unique_action_ratios) / len(unique_action_ratios) if unique_action_ratios else None
        ),
        "avg_reward": sum(e.total_reward for e in episodes) / n,
    }


def run_condition(
    agent,
    agent_type: str,
    puzzle: Puzzle,
    num_episodes: int,
    max_steps: int,
    condition_metadata: dict | None = None,
) -> dict:
    """Run all episodes for one condition (agent type)."""
    print(f"\n{'='*60}")
    print(f"Running {num_episodes} episodes: {agent_type} on {puzzle.name}")
    print(f"{'='*60}")

    episodes = []
    for i in range(1, num_episodes + 1):
        t0 = time.time()
        result = run_episode(agent, puzzle, max_steps=max_steps)
        elapsed = time.time() - t0

        status = "SUCCESS" if result.success else "FAILED"
        print(
            f"  Episode {i:3d}/{num_episodes}: {status} | "
            f"steps={len(result.steps):2d} | "
            f"parse_fail={result.parse_failures} | "
            f"illegal={result.illegal_actions} | "
            f"reward={result.total_reward:.1f} | "
            f"{elapsed:.1f}s"
        )
        episodes.append(result)

    summary = compute_summary(episodes)
    puzzle_meta = benchmark_metadata(puzzle)
    metadata = condition_metadata or {
        "model": f"{MODEL_REPO}/{MODEL_FILE}",
        "model_repo": MODEL_REPO,
        "model_file": MODEL_FILE,
        "model_ctx": MODEL_CTX,
        "backend": "llama-cpp-python",
        "uses_prompt": True,
        "generation": {
            "adapter": "outlines.from_llamacpp",
            "temperature": None,
            "max_tokens": None,
        },
    }
    return {
        "agent_type": agent_type,
        "puzzle_name": puzzle.name,
        **puzzle_meta,
        **metadata,
        "max_steps": max_steps,
        "summary": summary,
        "episodes": [e.to_dict() for e in episodes],
    }


def print_comparison(results: list[dict]) -> None:
    """Print a side-by-side comparison table."""
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")

    headers = ["Metric"] + [r["agent_type"] for r in results]
    rows = [
        ("Success rate", [f"{r['summary']['success_rate']:.0%}" for r in results]),
        ("Parse failure rate", [f"{r['summary']['parse_failure_rate']:.1%}" for r in results]),
        ("Illegal action rate", [f"{r['summary']['illegal_action_rate']:.1%}" for r in results]),
        ("Avg steps", [f"{r['summary']['avg_steps']:.1f}" for r in results]),
        ("Avg steps (success)", [
            f"{r['summary']['avg_steps_to_completion']:.1f}"
            if r['summary']['avg_steps_to_completion'] is not None else "N/A"
            for r in results
        ]),
        ("Avg unique action ratio", [
            f"{r['summary']['avg_unique_action_ratio']:.2f}"
            if r['summary']['avg_unique_action_ratio'] is not None else "N/A"
            for r in results
        ]),
        ("Avg reward", [f"{r['summary']['avg_reward']:.2f}" for r in results]),
    ]

    col_width = max(len(h) for h in headers + [r[0] for r in rows]) + 2
    val_width = 16

    print(f"{'Metric':<{col_width}}", end="")
    for r in results:
        print(f"{r['agent_type']:>{val_width}}", end="")
    print()
    print("-" * (col_width + val_width * len(results)))

    for label, values in rows:
        print(f"{label:<{col_width}}", end="")
        for v in values:
            print(f"{v:>{val_width}}", end="")
        print()


def main():
    puzzle_names = list(PUZZLE_REGISTRY.keys())
    parser = argparse.ArgumentParser(description="Run constrained vs unconstrained agent experiment")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes per condition")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE, help="Max steps per episode")
    parser.add_argument("--puzzle", type=str, default="easy_linear_flat",
                        choices=puzzle_names + ["all"],
                        help="Puzzle to run (default: easy_linear_flat). Use 'all' to run all puzzles.")
    parser.add_argument("--constraint-type", type=str, default="choice",
                        choices=["choice", "regex"],
                        help="Constraint type for the constrained agent (default: choice)")
    parser.add_argument("--include-random", action="store_true",
                        help="Also run a non-LLM random valid-action baseline")
    parser.add_argument("--random-only", action="store_true",
                        help="Run only the random valid-action baseline; does not load the LLM")
    parser.add_argument("--random-seed", type=int, default=None,
                        help="Optional seed for the random valid-action baseline")
    parser.add_argument("--hardware-note", type=str, default=None,
                        help="Optional hardware note stored in experiment logs")
    args = parser.parse_args()

    llm = None
    if not args.random_only:
        print(f"Loading model: {MODEL_REPO}/{MODEL_FILE}")
        llm = Llama.from_pretrained(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            n_ctx=MODEL_CTX,
            n_gpu_layers=-1,
            verbose=False,
        )

    # Determine which puzzles to run
    if args.puzzle == "all":
        puzzles = [cls() for cls in PUZZLE_REGISTRY.values()]
    else:
        puzzles = [PUZZLE_REGISTRY[args.puzzle]()]

    # Map constraint type to agent class and label
    CONSTRAINT_AGENTS = {
        "choice": (ConstrainedAgent, "constrained_choice"),
        "regex": (ConstrainedRegexAgent, "constrained_regex"),
    }

    constrained_cls, constrained_label = CONSTRAINT_AGENTS[args.constraint_type]

    for puzzle in puzzles:
        results = []
        if not args.random_only:
            assert llm is not None
            # Run both model-backed conditions with the same model instance
            unconstrained_agent = UnconstrainedAgent(llm)
            constrained_agent = constrained_cls(llm)

            results.append(run_condition(unconstrained_agent, "unconstrained", puzzle, args.episodes, args.max_steps))
            results.append(run_condition(constrained_agent, constrained_label, puzzle, args.episodes, args.max_steps))

        if args.include_random or args.random_only:
            random_agent = RandomAgent(seed=args.random_seed)
            random_condition_metadata = {
                "model": "none",
                "model_repo": None,
                "model_file": None,
                "model_ctx": None,
                "backend": "python-random",
                "backend_version": platform.python_version(),
                "uses_prompt": False,
                "generation": {
                    "sampling": "uniform_random_valid_action",
                },
            }
            results.append(run_condition(
                random_agent,
                "random_valid",
                puzzle,
                args.episodes,
                args.max_steps,
                random_condition_metadata,
            ))

        # Print comparison
        print_comparison(results)

        # Save full log
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = LOG_DIR / f"experiment_{puzzle.name}_{timestamp}.json"
        puzzle_meta = benchmark_metadata(puzzle)
        runtime_meta = (
            random_runtime_metadata(args.hardware_note)
            if args.random_only
            else runtime_metadata(args.hardware_note)
        )
        log_data = {
            "timestamp": timestamp,
            "puzzle_name": puzzle.name,
            **puzzle_meta,
            "constraint_type": "none" if args.random_only else args.constraint_type,
            "episodes_per_condition": args.episodes,
            "max_steps": args.max_steps,
            "include_random": args.include_random or args.random_only,
            "random_seed": args.random_seed,
            **prompt_metadata(),
            **runtime_meta,
            "results": results,
        }
        with open(log_path, "w") as f:
            json.dump(log_data, f, indent=2)
        print(f"\nFull log saved to: {log_path}")


if __name__ == "__main__":
    main()
