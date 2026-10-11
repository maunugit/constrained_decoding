"""Run paired unconstrained and Choice constraint-tightness conditions."""

import argparse
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from agents.constrained import ChoiceAgent
from agents.random_agent import RandomAgent
from agents.unconstrained import (
    HISTORY_WINDOW,
    PARSER_VERSION,
    PROMPT_TEMPLATE,
    PROMPT_VERSION,
    UnconstrainedAgent,
)
from agents.game_loop import (
    FEEDBACK_ILLEGAL,
    FEEDBACK_PARSE_FAILURE,
    FEEDBACK_VERSION,
    run_episode,
    EpisodeResult,
)
from agents.prompting import PROMPT_VARIANTS, prompt_variant_metadata
from environment.action_language import describe_action_language
from environment.puzzle_base import Puzzle
from environment.benchmark_snapshot import build_puzzle_snapshot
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
from config import (
    DEFAULT_MODEL_SEED,
    DEFAULT_RANDOM_SEED,
    GENERATION_VERSION,
    LOCAL_GENERATION_SETTINGS,
    LOG_DIR,
    MAX_STEPS_PER_EPISODE,
    MODEL_CTX,
    MODEL_FILE,
    MODEL_REPO,
)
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
from model_artifact import load_local_model


# Registry of available puzzles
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

PUZZLE_FAMILIES: dict[str, tuple[str, ...]] = {
    "easy_linear": ("easy_linear_flat", "easy_linear_param"),
    "medium_branching": ("medium_branching_flat", "medium_branching_param"),
    "medium_backtracking": (
        "medium_backtracking_flat",
        "medium_backtracking_param",
    ),
    "moderate_legality": (
        "moderate_legality_flat",
        "moderate_legality_param",
    ),
    "hard_planning": ("hard_planning_flat",),
}

MAX_EXPLICIT_SEED = (2**32) - 2  # 2**32 - 1 is llama.cpp's random-seed sentinel


def resolve_puzzle_selection(selection: str) -> list[Puzzle]:
    """Instantiate one puzzle, one matched family, or the full registry."""
    if selection == "all":
        names = tuple(PUZZLE_REGISTRY)
    elif selection in PUZZLE_FAMILIES:
        names = PUZZLE_FAMILIES[selection]
    elif selection in PUZZLE_REGISTRY:
        names = (selection,)
    elif selection == "all_flat":
        # Experiment 2 Stage 1: the five flat renderings only.
        names = tuple(name for name in PUZZLE_REGISTRY if name.endswith("_flat"))
    else:
        raise ValueError(f"Unknown puzzle or family: {selection!r}")
    return [PUZZLE_REGISTRY[name]() for name in names]


def build_episode_seed_schedule(base_seed: int, num_episodes: int) -> list[int]:
    """Build an order-independent deterministic seed schedule.

    The same schedule is supplied to every model-backed condition. Resetting
    the sampler at each episode boundary prevents earlier conditions, longer
    trajectories, or earlier puzzles from changing later episode seeds.
    """
    if not 0 <= base_seed <= MAX_EXPLICIT_SEED:
        raise ValueError(f"base_seed must be between 0 and {MAX_EXPLICIT_SEED}")
    if num_episodes < 0:
        raise ValueError("num_episodes must be non-negative")
    modulus = MAX_EXPLICIT_SEED + 1
    return [(base_seed + i) % modulus for i in range(num_episodes)]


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


def prompt_metadata(prompt_variant: str = "exp1") -> dict:
    """Return prompt/parser metadata that should be stored with every experiment."""
    variant_meta = {}
    if prompt_variant != "exp1":
        # Experiment 2: record the variant, its template, and the feedback rules.
        variant_meta = {
            **prompt_variant_metadata(prompt_variant),
            "environment_feedback": {
                "enabled": True,
                "version": FEEDBACK_VERSION,
                "after_parse_failure": FEEDBACK_PARSE_FAILURE,
                "after_illegal_action": FEEDBACK_ILLEGAL,
                "placement": "appended_to_next_observation_shown_to_agent",
            },
        }
    return {
        "prompt_version": PROMPT_VERSION,
        "prompt_template": PROMPT_TEMPLATE,
        **variant_meta,
        "history_window": HISTORY_WINDOW,
        "parser_version": PARSER_VERSION,
        "parser_strategy": [
            "exact_match",
            "case_insensitive_match",
            "normalized_filler_word_match",
            "longest_first_substring_match",
        ],
        "parser_scope": "puzzle_wide_action_space",
        "output_taxonomy": [
            "exact_canonical_action",
            "parseable_recognized_action",
            "state_legal_action",
            "applied_action",
        ],
    }


def runtime_metadata(
    hardware_note: str | None,
    model_seed: int,
    episode_seeds: list[int],
    model_artifact: dict | None = None,
) -> dict:
    """Collect reproducibility metadata for the model/backend runtime."""
    note = hardware_note or os.getenv("EXPERIMENT_HARDWARE_NOTE", "")
    artifact = model_artifact or {
        "source": "unresolved",
        "repository": MODEL_REPO,
        "filename": MODEL_FILE,
        "requested_revision": None,
        "resolved_revision": None,
        "sha256": None,
        "size_bytes": None,
    }
    return {
        "model_repo": artifact.get("repository"),
        "model_file": artifact.get("filename"),
        "model_ctx": MODEL_CTX,
        "model": (
            f"{artifact['repository']}/{artifact['filename']}"
            if artifact.get("repository")
            else f"local/{artifact['filename']}"
        ),
        "model_artifact": artifact,
        "backend": "llama-cpp-python",
        "backend_version": package_version("llama-cpp-python"),
        "uses_prompt": True,
        "generation": {
            "version": GENERATION_VERSION,
            "adapter": "outlines.from_llamacpp",
            **LOCAL_GENERATION_SETTINGS,
            "seed_policy": "reset_sampler_per_episode_base_plus_index",
            "base_seed": model_seed,
            "episode_seeds": episode_seeds,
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


def random_runtime_metadata(
    hardware_note: str | None,
    random_seed: int,
    episode_seeds: list[int],
) -> dict:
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
            "seed_policy": "reset_rng_per_episode_base_plus_index",
            "base_seed": random_seed,
            "episode_seeds": episode_seeds,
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
    total_exact = sum(e.exact_action_outputs for e in episodes)
    total_parseable = sum(e.parseable_actions for e in episodes)
    total_recoveries = sum(e.parser_recoveries for e in episodes)
    total_legal = sum(e.legal_actions for e in episodes)
    total_actions = sum(len(e.steps) for e in episodes)

    # Steps to completion (only for successful episodes)
    successful_steps = [len(e.steps) for e in episodes if e.success]

    # Legacy within-episode diversity diagnostic retained for log-schema
    # compatibility. Thesis-facing loop analysis uses repeated state-attempt
    # pairs in analyze.py instead.
    unique_action_ratios = []
    for e in episodes:
        actions = [s.action_taken for s in e.steps if s.action_taken is not None]
        if actions:
            unique_action_ratios.append(len(set(actions)) / len(actions))

    return {
        "episodes": n,
        "success_rate": successes / n,
        "successes": successes,
        "exact_action_rate": total_exact / total_actions if total_actions else 0,
        "total_exact_action_outputs": total_exact,
        "parseable_action_rate": total_parseable / total_actions if total_actions else 0,
        "total_parseable_actions": total_parseable,
        "parser_recovery_rate": total_recoveries / total_actions if total_actions else 0,
        "total_parser_recoveries": total_recoveries,
        "parse_failure_rate": total_parse_failures / total_actions if total_actions else 0,
        "total_parse_failures": total_parse_failures,
        "illegal_action_rate": total_illegal / total_actions if total_actions else 0,
        "total_illegal_actions": total_illegal,
        "legal_action_rate": total_legal / total_actions if total_actions else 0,
        "total_legal_actions": total_legal,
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
    episode_seeds: list[int] | None = None,
    env_feedback: bool = False,
) -> dict:
    """Run all episodes for one condition (agent type)."""
    print(f"\n{'='*60}")
    print(f"Running {num_episodes} episodes: {agent_type} on {puzzle.name}")
    print(f"{'='*60}")

    seeds: list[int | None]
    if episode_seeds is None:
        seeds = [None] * num_episodes
    else:
        if len(episode_seeds) != num_episodes:
            raise ValueError("episode_seeds length must equal num_episodes")
        seeds = list(episode_seeds)

    episodes = []
    for i, episode_seed in enumerate(seeds, start=1):
        t0 = time.time()
        result = run_episode(
            agent,
            puzzle,
            max_steps=max_steps,
            seed=episode_seed,
            env_feedback=env_feedback,
        )
        elapsed = time.time() - t0

        status = "SUCCESS" if result.success else "FAILED"
        print(
            f"  Episode {i:3d}/{num_episodes}: {status} | "
            f"steps={len(result.steps):2d} | "
            f"parse_fail={result.parse_failures} | "
            f"illegal={result.illegal_actions} | "
            f"seed={episode_seed} | "
            f"reward={result.total_reward:.1f} | "
            f"{elapsed:.1f}s"
        )
        episodes.append(result)

    summary = compute_summary(episodes)
    puzzle_meta = benchmark_metadata(puzzle)
    # Model/runtime settings live once at the top level of the experiment log.
    # Conditions contain only overrides (for example, the random baseline), so
    # exporters cannot accidentally prefer incomplete duplicated settings.
    default_metadata = {"uses_prompt": True}
    metadata = {**default_metadata, **(condition_metadata or {})}
    return {
        "agent_type": agent_type,
        "puzzle_name": puzzle.name,
        **puzzle_meta,
        **metadata,
        "max_steps": max_steps,
        "episode_seeds": seeds,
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
        ("Exact action rate", [f"{r['summary']['exact_action_rate']:.1%}" for r in results]),
        ("Parseable action rate", [f"{r['summary']['parseable_action_rate']:.1%}" for r in results]),
        ("Parse failure rate", [f"{r['summary']['parse_failure_rate']:.1%}" for r in results]),
        ("Illegal action rate", [f"{r['summary']['illegal_action_rate']:.1%}" for r in results]),
        ("Legal action rate", [f"{r['summary']['legal_action_rate']:.1%}" for r in results]),
        ("Avg steps", [f"{r['summary']['avg_steps']:.1f}" for r in results]),
        ("Avg steps (success)", [
            f"{r['summary']['avg_steps_to_completion']:.1f}"
            if r['summary']['avg_steps_to_completion'] is not None else "N/A"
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
    puzzle_families = list(PUZZLE_FAMILIES.keys())
    parser = argparse.ArgumentParser(
        description="Run unconstrained and Choice constraint-tightness conditions"
    )
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes per condition")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EPISODE, help="Max steps per episode")
    parser.add_argument("--puzzle", type=str, default="easy_linear_flat",
                        choices=puzzle_names + puzzle_families + ["all", "all_flat"],
                        help=(
                            "Puzzle or matched family to run (default: "
                            "easy_linear_flat). Use 'all' for every puzzle."
                        ))
    parser.add_argument("--include-random", action="store_true",
                        help="Also run a non-LLM random valid-action baseline")
    parser.add_argument("--random-only", action="store_true",
                        help="Run only the random valid-action baseline; does not load the LLM")
    parser.add_argument("--model-seed", type=int, default=DEFAULT_MODEL_SEED,
                        help="Base seed for the per-episode local-model seed schedule")
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED,
                        help="Base seed for the per-episode random-baseline seed schedule")
    parser.add_argument("--hardware-note", type=str, default=None,
                        help="Optional hardware note stored in experiment logs")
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
        "--prompt-variant",
        choices=PROMPT_VARIANTS,
        default="exp1",
        help=(
            "exp1 = Experiment 1 prompt (default). Experiment 2 (all with environment "
            "feedback): L0 = current valid actions; L1 = all actions in the puzzle; "
            "L2 = action format only"
        ),
    )
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Refuse to run when the Git worktree is dirty",
    )
    args = parser.parse_args()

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

    # seed schedule for n episodes
    model_episode_seeds = build_episode_seed_schedule(args.model_seed, args.episodes)
    random_episode_seeds = build_episode_seed_schedule(args.random_seed, args.episodes)

    env_feedback = args.prompt_variant != "exp1"
    if args.random_only and args.prompt_variant != "exp1":
        raise SystemExit("--prompt-variant applies to model conditions, not --random-only")

    llm = None
    model_artifact = None
    if not args.random_only:
        print(f"Resolving and checksumming model: {MODEL_REPO}/{MODEL_FILE}")
        llm, model_artifact = load_local_model(args.model_seed)
        print(
            f"Model revision: {model_artifact.get('resolved_revision') or 'local'} | "
            f"SHA-256: {model_artifact['sha256']}"
        )

    puzzles = resolve_puzzle_selection(args.puzzle)

    log_artifacts: list[dict] = []
    for puzzle in puzzles:
        puzzle_snapshot = build_puzzle_snapshot(puzzle)
        results = []
        if not args.random_only:
            assert llm is not None
            # Every model-backed condition receives the same episode seed
            # schedule. Only the decoding constraint scope changes.
            variant = args.prompt_variant
            unconstrained_agent = UnconstrainedAgent(llm, prompt_variant=variant)
            canonical_choice_agent = ChoiceAgent(llm, scope="canonical", prompt_variant=variant)
            state_valid_choice_agent = ChoiceAgent(llm, scope="state_valid", prompt_variant=variant)

            results.append(run_condition(
                unconstrained_agent,
                "unconstrained",
                puzzle,
                args.episodes,
                args.max_steps,
                condition_metadata={
                    "constraint_type": "none",
                    "constraint_scope": "none",
                    "guarantees_exact_parseability": False,
                    "guarantees_state_legality": False,
                },
                episode_seeds=model_episode_seeds,
                env_feedback=env_feedback,
            ))
            results.append(run_condition(
                canonical_choice_agent,
                "canonical_choice",
                puzzle,
                args.episodes,
                args.max_steps,
                condition_metadata={
                    "constraint_type": "choice",
                    "constraint_scope": "puzzle_wide_action_space",
                    "guarantees_exact_parseability": True,
                    "guarantees_state_legality": False,
                },
                episode_seeds=model_episode_seeds,
                env_feedback=env_feedback,
            ))
            results.append(run_condition(
                state_valid_choice_agent,
                "state_valid_choice",
                puzzle,
                args.episodes,
                args.max_steps,
                condition_metadata={
                    "constraint_type": "choice",
                    "constraint_scope": "current_valid_actions",
                    "guarantees_exact_parseability": True,
                    "guarantees_state_legality": True,
                },
                episode_seeds=model_episode_seeds,
                env_feedback=env_feedback,
            ))

        if args.include_random or args.random_only:
            random_agent = RandomAgent()
            random_condition_metadata = {
                "model": "none",
                "model_repo": None,
                "model_file": None,
                "model_ctx": None,
                "backend": "python-random",
                "backend_version": platform.python_version(),
                "uses_prompt": False,
                "constraint_type": "none",
                "constraint_scope": "current_valid_actions",
                "guarantees_exact_parseability": True,
                "guarantees_state_legality": True,
                "generation": {
                    "sampling": "uniform_random_valid_action",
                    "seed_policy": "reset_rng_per_episode_base_plus_index",
                    "base_seed": args.random_seed,
                    "episode_seeds": random_episode_seeds,
                },
            }
            results.append(run_condition(
                random_agent,
                "random_valid",
                puzzle,
                args.episodes,
                args.max_steps,
                random_condition_metadata,
                episode_seeds=random_episode_seeds,
            ))

        # Print comparison
        print_comparison(results)

        # Save full log
        timestamp = started_at.strftime("%Y%m%d_%H%M%S")
        log_path = args.output_dir / f"experiment_{run_id}_{puzzle.name}.json"
        puzzle_meta = benchmark_metadata(puzzle)
        runtime_meta = (
            random_runtime_metadata(
                args.hardware_note,
                args.random_seed,
                random_episode_seeds,
            )
            if args.random_only
            else runtime_metadata(
                args.hardware_note,
                args.model_seed,
                model_episode_seeds,
                model_artifact,
            )
        )
        log_data = {
            "log_schema_version": "experiment_log_v2_provenance",
            "run_id": run_id,
            "timestamp": timestamp,
            "timestamp_utc": utc_iso(started_at),
            "puzzle_name": puzzle.name,
            **puzzle_meta,
            "constraint_type": "none" if args.random_only else "choice",
            "constraint_design": (
                "random_valid_only" if args.random_only else "choice_tightness"
            ),
            "constraint_scopes": (
                []
                if args.random_only
                else ["puzzle_wide_action_space", "current_valid_actions"]
            ),
            "episodes_per_condition": args.episodes,
            "max_steps": args.max_steps,
            "include_random": args.include_random or args.random_only,
            "model_seed": None if args.random_only else args.model_seed,
            "model_episode_seeds": [] if args.random_only else model_episode_seeds,
            "random_seed": args.random_seed,
            "random_episode_seeds": (
                random_episode_seeds
                if args.include_random or args.random_only
                else []
            ),
            "seed_design": {
                "schedule": "base_seed_plus_zero_based_episode_index",
                "sampler_reset": "before_every_episode",
                "model_conditions_share_episode_seeds": not args.random_only,
                "pairing_scope": (
                    "common_initial_sampler_state_only; trajectories and random "
                    "draw consumption may diverge after the first decision"
                ),
            },
            "action_space": puzzle.get_action_space(),
            "puzzle_fingerprint_sha256": puzzle_snapshot["fingerprint_sha256"],
            "puzzle_snapshot": puzzle_snapshot,
            "provenance": provenance,
            **prompt_metadata(args.prompt_variant),
            **(
                {
                    "experiment": "experiment_2",
                    "action_grammar": describe_action_language(puzzle.get_action_space()),
                    "sampler_reseeding": (
                        "llama-cpp-python 0.3.16 re-seeds the sampler at every generation "
                        "call from a deterministic chain started by the episode seed"
                    ),
                }
                if args.prompt_variant != "exp1"
                else {}
            ),
            **runtime_meta,
            "results": results,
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
        "intended_comparisons": (
            ["random_valid_baseline"]
            if args.random_only
            else [
                "unconstrained_vs_canonical_choice",
                "canonical_choice_vs_state_valid_choice",
                *(["state_valid_choice_vs_random_valid"] if args.include_random else []),
            ]
        ),
        "conditions": (
            ["random_valid"]
            if args.random_only
            else [
                "unconstrained",
                "canonical_choice",
                "state_valid_choice",
                *(["random_valid"] if args.include_random else []),
            ]
        ),
        "puzzles": [puzzle.name for puzzle in puzzles],
        "prompt_variant": args.prompt_variant,
        "provenance": provenance,
        "model_artifact": model_artifact,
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
