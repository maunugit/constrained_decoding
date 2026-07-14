"""Run an Anthropic API model as an unconstrained frontier-model baseline.

This script is intentionally separate from run_experiment.py because it does
not perform local hard-constrained decoding. Claude generates free text, and
the same parser used by the local unconstrained agent maps that output to a
valid action when possible.
"""

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from uuid import uuid4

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
from environment.benchmark_snapshot import build_puzzle_snapshot
from experiment_provenance import (
    MANIFEST_SCHEMA_VERSION,
    build_provenance,
    relative_artifact_path,
    resolve_run_output_dir,
    sha256_file,
    utc_iso,
    utc_now,
    write_json,
)
from run_experiment import (
    PUZZLE_FAMILIES,
    PUZZLE_REGISTRY,
    benchmark_metadata,
    compute_summary,
    package_version,
    prompt_metadata,
    print_comparison,
    resolve_puzzle_selection,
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
            "seed_policy": "not_supported_by_provider_api",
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
        "constraint_scope": "none",
        "guarantees_exact_parseability": False,
        "guarantees_state_legality": False,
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
            "seed_policy": "not_supported_by_provider_api",
        },
        "max_steps": max_steps,
        "summary": compute_summary(episodes),
        "episodes": [e.to_dict() for e in episodes],
    }


def parse_args() -> argparse.Namespace:
    puzzle_names = list(PUZZLE_REGISTRY.keys())
    puzzle_families = list(PUZZLE_FAMILIES.keys())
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
        choices=puzzle_names + puzzle_families + ["all"],
        help="Puzzle or matched family to run. Use 'all' for every puzzle.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=ANTHROPIC_MODEL,
        help=(
            "Anthropic model name. Defaults to the pinned claude-sonnet-4-6; "
            "ANTHROPIC_MODEL may override it."
        ),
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Exact directory for logs and manifest. By default, exploratory "
            "runs use logs/<UTC-date>/<run-id>/"
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional human label prefixed to the automatic run-directory name",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest path (default: <output-dir>/run_manifest_<run-id>.json)",
    )
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Refuse to run when the Git worktree is dirty",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    started_at = utc_now()
    run_id = f"{started_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    try:
        args.output_dir = resolve_run_output_dir(
            requested_output_dir=args.output_dir,
            log_dir=LOG_DIR,
            started_at=started_at,
            run_id=run_id,
            run_name=args.run_name,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    provenance = build_provenance(
        run_id=run_id,
        started_at=started_at,
        argv=sys.argv,
        parsed_arguments=vars(args),
    )
    if args.require_clean and provenance["git"]["dirty"] is not False:
        raise SystemExit(
            "Refusing final run because the Git worktree is dirty or its status "
            "could not be determined. Commit the intended source first."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest or (
        args.output_dir / f"run_manifest_{run_id}.json"
    )
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite existing run manifest: {manifest_path}")

    if not ANTHROPIC_API_KEY:
        raise SystemExit("ANTHROPIC_API_KEY is missing. Add it to .env or export it before running.")
    if not args.model:
        raise SystemExit("Anthropic model is empty. Set ANTHROPIC_MODEL or pass --model.")

    puzzles = resolve_puzzle_selection(args.puzzle)

    print(f"Using Anthropic model: {args.model}")
    print("Condition: anthropic_unconstrained (free text + existing action parser)")

    log_artifacts: list[dict] = []
    for puzzle in puzzles:
        puzzle_snapshot = build_puzzle_snapshot(puzzle)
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

        timestamp = started_at.strftime("%Y%m%d_%H%M%S")
        log_path = args.output_dir / f"experiment_{run_id}_anthropic_{puzzle.name}.json"
        puzzle_meta = benchmark_metadata(puzzle)
        runtime_meta = api_runtime_metadata(args.model, args.max_tokens, args.hardware_note)
        log_data = {
            "log_schema_version": "experiment_log_v2_provenance",
            "run_id": run_id,
            "timestamp": timestamp,
            "timestamp_utc": utc_iso(started_at),
            "experiment_kind": "api_unconstrained_baseline",
            "puzzle_name": puzzle.name,
            **puzzle_meta,
            "constraint_type": "none",
            "constraint_design": "unconstrained_api_baseline",
            "episodes_per_condition": args.episodes,
            "max_steps": args.max_steps,
            "max_tokens": args.max_tokens,
            "action_space": puzzle.get_action_space(),
            "puzzle_fingerprint_sha256": puzzle_snapshot["fingerprint_sha256"],
            "puzzle_snapshot": puzzle_snapshot,
            "provenance": provenance,
            **prompt_metadata(),
            **runtime_meta,
            "results": [result],
        }
        write_json(log_path, log_data)
        log_artifacts.append({
            "path": log_path,
            "puzzle_name": puzzle.name,
            "sha256": sha256_file(log_path),
        })
        print(f"\nFull log saved to: {log_path}")

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at_utc": utc_iso(utc_now()),
        "status": "complete",
        "selection_policy": "exact_files_only",
        "intended_comparisons": ["anthropic_unconstrained_curiosity_baseline"],
        "conditions": ["anthropic_unconstrained"],
        "puzzles": [puzzle.name for puzzle in puzzles],
        "provenance": provenance,
        "model_artifact": None,
        "log_files": [
            {
                "path": relative_artifact_path(item["path"], manifest_path),
                "puzzle_name": item["puzzle_name"],
                "sha256": item["sha256"],
            }
            for item in log_artifacts
        ],
    }
    write_json(manifest_path, manifest)
    print(f"Run manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
