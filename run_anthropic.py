"""Run an Anthropic API model as an unconstrained frontier-model baseline.

This script is intentionally separate from run_experiment.py because it does
not perform local hard-constrained decoding. Claude generates free text, and
the same parser used by the local unconstrained agent maps that output to a
valid action when possible.
"""

import argparse
import json
import os
import platform
import time
from datetime import datetime

from agents.anthropic_unconstrained import AnthropicUnconstrainedAgent
from agents.game_loop import EpisodeResult, run_episode
from config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MAX_TOKENS,
    ANTHROPIC_MODEL,
    LOG_DIR,
    MAX_STEPS_PER_EPISODE,
)
from environment.puzzle_base import Puzzle
from run_experiment import (
    PUZZLE_REGISTRY,
    benchmark_metadata,
    compute_summary,
    package_version,
    prompt_metadata,
    print_comparison,
)


def api_runtime_metadata(model_name: str, max_tokens: int, hardware_note: str | None) -> dict:
    """Collect reproducibility metadata for Anthropic API baseline logs."""
    note = hardware_note or os.getenv("EXPERIMENT_HARDWARE_NOTE", "Anthropic API remote inference")
    return {
        "model_provider": "anthropic",
        "model_repo": None,
        "model_file": model_name,
        "model_ctx": None,
        "model": model_name,
        "backend": "anthropic-api",
        "backend_version": package_version("anthropic"),
        "uses_prompt": True,
        "generation": {
            "api": "anthropic.messages.create",
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        "hardware": {
            "note": note,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
    }


def run_anthropic_condition(
    agent: AnthropicUnconstrainedAgent,
    puzzle: Puzzle,
    num_episodes: int,
    max_steps: int,
    model_name: str,
) -> dict:
    """Run all Anthropic baseline episodes for one puzzle."""
    agent_type = "anthropic_unconstrained"
    print(f"\n{'='*60}")
    print(f"Running {num_episodes} episodes: {agent_type} on {puzzle.name}")
    print(f"{'='*60}")

    episodes: list[EpisodeResult] = []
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

    puzzle_meta = benchmark_metadata(puzzle)
    return {
        "agent_type": agent_type,
        "puzzle_name": puzzle.name,
        **puzzle_meta,
        "constraint_type": "none",
        "model_provider": "anthropic",
        "model": model_name,
        "model_repo": None,
        "model_file": model_name,
        "model_ctx": None,
        "backend": "anthropic-api",
        "uses_prompt": True,
        "generation": {
            "api": "anthropic.messages.create",
            "temperature": 0,
            "max_tokens": agent.max_tokens,
        },
        "max_steps": max_steps,
        "summary": compute_summary(episodes),
        "episodes": [e.to_dict() for e in episodes],
    }


def parse_args() -> argparse.Namespace:
    puzzle_names = list(PUZZLE_REGISTRY.keys())
    parser = argparse.ArgumentParser(
        description="Run an Anthropic API model as an unconstrained puzzle baseline"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes to run. Defaults to 5 to avoid accidental API spend.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS_PER_EPISODE,
        help="Max steps per episode",
    )
    parser.add_argument(
        "--puzzle",
        type=str,
        default="easy_linear_flat",
        choices=puzzle_names + ["all"],
        help="Puzzle to run. Use 'all' to run all puzzles.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=ANTHROPIC_MODEL,
        help="Anthropic model name. Defaults to ANTHROPIC_MODEL from .env.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=ANTHROPIC_MAX_TOKENS,
        help="Max output tokens per action selection",
    )
    parser.add_argument(
        "--hardware-note",
        type=str,
        default=None,
        help="Optional local runner / API note stored in experiment logs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not ANTHROPIC_API_KEY:
        raise SystemExit("ANTHROPIC_API_KEY is missing. Add it to .env or export it before running.")
    if not args.model:
        raise SystemExit("ANTHROPIC_MODEL is missing. Add it to .env or pass --model.")

    if args.puzzle == "all":
        puzzles = [cls() for cls in PUZZLE_REGISTRY.values()]
    else:
        puzzles = [PUZZLE_REGISTRY[args.puzzle]()]

    print(f"Using Anthropic model: {args.model}")
    print("Condition: anthropic_unconstrained (free text + existing action parser)")

    for puzzle in puzzles:
        agent = AnthropicUnconstrainedAgent(
            model_name=args.model,
            max_tokens=args.max_tokens,
        )
        result = run_anthropic_condition(
            agent=agent,
            puzzle=puzzle,
            num_episodes=args.episodes,
            max_steps=args.max_steps,
            model_name=args.model,
        )

        print_comparison([result])

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = LOG_DIR / f"experiment_anthropic_{puzzle.name}_{timestamp}.json"
        puzzle_meta = benchmark_metadata(puzzle)
        runtime_meta = api_runtime_metadata(args.model, args.max_tokens, args.hardware_note)
        log_data = {
            "timestamp": timestamp,
            "experiment_kind": "api_unconstrained_baseline",
            "puzzle_name": puzzle.name,
            **puzzle_meta,
            "constraint_type": "none",
            "episodes_per_condition": args.episodes,
            "max_steps": args.max_steps,
            "max_tokens": args.max_tokens,
            **prompt_metadata(),
            **runtime_meta,
            "results": [result],
        }
        with open(log_path, "w") as f:
            json.dump(log_data, f, indent=2)
        print(f"\nFull log saved to: {log_path}")


if __name__ == "__main__":
    main()
