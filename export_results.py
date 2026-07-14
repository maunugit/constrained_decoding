"""Export experiment JSON logs to thesis-friendly CSV and Markdown tables.

Usage:
    uv run python export_results.py --manifest artifacts/final/run_manifest_xxx.json
    uv run python export_results.py logs/experiment_medium_backtracking_param_*.json
    uv run python export_results.py --latest --format markdown
    uv run python export_results.py --all  # exploratory only
"""

import argparse
import csv
import glob
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from analyze import (
    check_determinism,
    decision_quality_summary,
    get_optimal_sequence,
    get_puzzle_and_solver,
    loop_summary,
    primary_metrics,
    solver_condition_summary,
)
from config import LOG_DIR
from experiment_provenance import (
    relative_artifact_path,
    sha256_file,
    utc_iso,
    utc_now,
    write_json,
)
from log_selection import (
    latest_experiment_log,
    manifest_log_paths,
    validate_publication_log,
)


FULL_COLUMNS = [
    "log_file",
    "log_schema_version",
    "run_id",
    "timestamp",
    "timestamp_utc",
    "experiment_kind",
    "puzzle_name",
    "benchmark_family",
    "benchmark_role",
    "action_representation",
    "top_level_constraint_type",
    "constraint_design",
    "agent_type",
    "condition_constraint_type",
    "condition_constraint_scope",
    "guarantees_exact_parseability",
    "guarantees_state_legality",
    "model_provider",
    "model",
    "model_repo",
    "model_file",
    "model_ctx",
    "backend",
    "backend_version",
    "uses_prompt",
    "prompt_version",
    "parser_version",
    "parser_scope",
    "action_space",
    "output_taxonomy",
    "generation_version",
    "temperature",
    "max_tokens",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "history_window",
    "episodes",
    "max_steps",
    "successes",
    "success_rate",
    "exact_action_rate",
    "parseable_action_rate",
    "parser_recovery_rate",
    "parse_failure_rate",
    "illegal_action_rate",
    "legal_action_rate",
    "avg_steps",
    "avg_steps_to_completion",
    "avg_reward",
    "optimal_rate",
    "avg_success_efficiency",
    "success_weighted_efficiency",
    "avg_excess_steps_on_success",
    "avg_total_regret",
    "avg_progress_rate",
    "avg_final_distance",
    "avg_best_distance",
    "avg_final_distance_reduction",
    "avg_best_distance_reduction",
    "avg_first_suboptimal_step",
    "perfect_episodes",
    "avg_recovery_steps",
    "total_unrecovered_errors",
    "total_errors",
    "state_attempt_loop_rate",
    "total_loop_intervals",
    "repeated_state_attempt_steps",
    "repeated_state_attempt_step_rate",
    "unique_attempt_trajectories",
    "all_attempt_trajectories_identical",
    "avg_attempt_entropy",
    "model_seed",
    "condition_episode_seeds",
    "random_seed",
    "random_episode_seeds",
    "seed_design",
    "hardware_note",
    "git_commit",
    "git_dirty",
    "dependency_lock_sha256",
    "model_requested_revision",
    "model_resolved_revision",
    "model_sha256",
    "puzzle_fingerprint_sha256",
]

MARKDOWN_COLUMNS = [
    "puzzle_name",
    "action_representation",
    "agent_type",
    "model",
    "episodes",
    "success_rate",
    "exact_action_rate",
    "parseable_action_rate",
    "parse_failure_rate",
    "illegal_action_rate",
    "legal_action_rate",
    "avg_steps",
    "avg_reward",
    "optimal_rate",
    "avg_success_efficiency",
    "success_weighted_efficiency",
    "avg_total_regret",
    "avg_progress_rate",
    "avg_final_distance",
    "avg_best_distance",
    "state_attempt_loop_rate",
]


def load_log(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def latest_log() -> Path:
    try:
        return latest_experiment_log(LOG_DIR)
    except FileNotFoundError:
        raise SystemExit("No experiment logs found in logs/")


def selected_logs(args: argparse.Namespace) -> tuple[list[Path], dict | None]:
    selectors = sum(bool(value) for value in (
        args.manifest,
        args.all,
        args.latest,
        args.log_files,
    ))
    if selectors == 0:
        raise SystemExit(
            "Select logs explicitly. Use --manifest for final thesis exports, "
            "or --latest/--all/a log path for exploratory exports."
        )
    if selectors > 1:
        raise SystemExit(
            "Use exactly one selector: --manifest, --latest, --all, or log paths."
        )

    manifest = None
    if args.manifest:
        manifest, logs = manifest_log_paths(args.manifest)
        for path in logs:
            validate_publication_log(load_log(path), manifest)
    elif args.all:
        print(
            "Warning: --all is exploratory and may mix pilots, duplicate runs, "
            "models, and baselines. Do not use it for final thesis tables; use "
            "--manifest.",
            file=sys.stderr,
        )
        logs = sorted(LOG_DIR.rglob("experiment_*.json"))
    elif args.latest:
        logs = [latest_log()]
    elif args.log_files:
        logs = []
        for pattern in args.log_files:
            matches = [Path(match) for match in sorted(glob.glob(pattern))]
            logs.extend(matches or [Path(pattern)])
    else:
        logs = [latest_log()]

    existing = [path for path in logs if path.exists()]
    missing = [path for path in logs if not path.exists()]
    for path in missing:
        print(f"Warning: skipped missing log file: {path}", file=sys.stderr)
    if not existing:
        raise SystemExit("No existing log files selected.")
    return existing, manifest


def value_from(condition: dict, log_data: dict, key: str, default: Any = None) -> Any:
    return condition.get(key, log_data.get(key, default))


def rows_from_log(path: Path, log_data: dict) -> list[dict]:
    optimal_sequence = get_optimal_sequence(log_data)
    puzzle, solver = get_puzzle_and_solver(log_data)
    rows = []

    for condition in log_data["results"]:
        pm = primary_metrics(condition, puzzle.get_action_space())
        dq = decision_quality_summary(condition, optimal_sequence)
        sm = solver_condition_summary(condition, puzzle, solver)
        loops = loop_summary(condition)
        det = check_determinism(condition)
        summary = condition.get("summary", {})
        hardware = log_data.get("hardware", {})
        generation = value_from(condition, log_data, "generation", {}) or {}

        row = {
            "log_file": str(path),
            "log_schema_version": log_data.get("log_schema_version"),
            "run_id": log_data.get("run_id"),
            "timestamp": log_data.get("timestamp"),
            "timestamp_utc": log_data.get("timestamp_utc"),
            "experiment_kind": log_data.get("experiment_kind", "local_comparison"),
            "puzzle_name": value_from(condition, log_data, "puzzle_name"),
            "benchmark_family": value_from(condition, log_data, "benchmark_family"),
            "benchmark_role": value_from(condition, log_data, "benchmark_role"),
            "action_representation": value_from(condition, log_data, "action_representation"),
            "top_level_constraint_type": log_data.get("constraint_type"),
            "constraint_design": log_data.get("constraint_design"),
            "agent_type": condition.get("agent_type"),
            "condition_constraint_type": condition.get("constraint_type"),
            "condition_constraint_scope": condition.get("constraint_scope"),
            "guarantees_exact_parseability": condition.get(
                "guarantees_exact_parseability"
            ),
            "guarantees_state_legality": condition.get(
                "guarantees_state_legality"
            ),
            "model_provider": value_from(condition, log_data, "model_provider"),
            "model": value_from(condition, log_data, "model"),
            "model_repo": value_from(condition, log_data, "model_repo"),
            "model_file": value_from(condition, log_data, "model_file"),
            "model_ctx": value_from(condition, log_data, "model_ctx"),
            "backend": value_from(condition, log_data, "backend"),
            "backend_version": value_from(condition, log_data, "backend_version"),
            "uses_prompt": value_from(condition, log_data, "uses_prompt"),
            "prompt_version": log_data.get("prompt_version"),
            "parser_version": log_data.get("parser_version"),
            "parser_scope": log_data.get("parser_scope"),
            "action_space": log_data.get("action_space"),
            "output_taxonomy": log_data.get("output_taxonomy"),
            "generation_version": generation.get("version"),
            "temperature": generation.get("temperature"),
            "max_tokens": generation.get("max_tokens"),
            "top_p": generation.get("top_p"),
            "top_k": generation.get("top_k"),
            "min_p": generation.get("min_p"),
            "typical_p": generation.get("typical_p"),
            "history_window": log_data.get("history_window"),
            "episodes": pm["episodes"],
            "max_steps": value_from(condition, log_data, "max_steps"),
            "successes": sum(1 for episode in condition["episodes"] if episode["success"]),
            "success_rate": pm["success_rate"],
            "exact_action_rate": pm["exact_action_rate"],
            "parseable_action_rate": pm["parseable_action_rate"],
            "parser_recovery_rate": pm["parser_recovery_rate"],
            "parse_failure_rate": pm["parse_failure_rate"],
            "illegal_action_rate": pm["illegal_action_rate"],
            "legal_action_rate": pm["legal_action_rate"],
            "avg_steps": summary.get("avg_steps"),
            "avg_steps_to_completion": summary.get("avg_steps_to_completion"),
            "avg_reward": summary.get("avg_reward"),
            "optimal_rate": dq.get("optimal_rate"),
            "avg_success_efficiency": dq.get("avg_success_efficiency"),
            "success_weighted_efficiency": dq.get("success_weighted_efficiency"),
            "avg_excess_steps_on_success": dq.get("avg_excess_steps_on_success"),
            "avg_total_regret": sm.get("avg_total_regret"),
            "avg_progress_rate": sm.get("avg_progress_rate"),
            "avg_final_distance": sm.get("avg_final_distance"),
            "avg_best_distance": sm.get("avg_best_distance"),
            "avg_final_distance_reduction": sm.get("avg_final_distance_reduction"),
            "avg_best_distance_reduction": sm.get("avg_best_distance_reduction"),
            "avg_first_suboptimal_step": sm.get("avg_first_suboptimal_step"),
            "perfect_episodes": sm.get("perfect_episodes"),
            "avg_recovery_steps": sm.get("avg_recovery_steps"),
            "total_unrecovered_errors": sm.get("total_unrecovered_errors"),
            "total_errors": sm.get("total_errors"),
            "state_attempt_loop_rate": loops.get("state_attempt_loop_rate"),
            "total_loop_intervals": loops.get("total_loop_intervals"),
            "repeated_state_attempt_steps": loops.get("repeated_state_attempt_steps"),
            "repeated_state_attempt_step_rate": loops.get("repeated_state_attempt_step_rate"),
            "unique_attempt_trajectories": det.get("unique_attempt_trajectories"),
            "all_attempt_trajectories_identical": det.get("all_attempt_trajectories_identical"),
            "avg_attempt_entropy": sm.get("avg_attempt_entropy"),
            "model_seed": log_data.get("model_seed"),
            "condition_episode_seeds": condition.get("episode_seeds"),
            "random_seed": log_data.get("random_seed"),
            "random_episode_seeds": log_data.get("random_episode_seeds"),
            "seed_design": log_data.get("seed_design"),
            "hardware_note": hardware.get("note") if isinstance(hardware, dict) else None,
            "git_commit": (log_data.get("provenance") or {}).get("git", {}).get("commit"),
            "git_dirty": (log_data.get("provenance") or {}).get("git", {}).get("dirty"),
            "dependency_lock_sha256": (
                (log_data.get("provenance") or {})
                .get("dependency_lock", {})
                .get("sha256")
            ),
            "model_requested_revision": (
                (log_data.get("model_artifact") or {}).get("requested_revision")
            ),
            "model_resolved_revision": (
                (log_data.get("model_artifact") or {}).get("resolved_revision")
            ),
            "model_sha256": (log_data.get("model_artifact") or {}).get("sha256"),
            "puzzle_fingerprint_sha256": log_data.get("puzzle_fingerprint_sha256"),
        }
        rows.append(row)

    return rows


def format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_markdown_cell(column: str, value: Any) -> str:
    if value is None:
        return ""
    if column.endswith("_rate") and isinstance(value, float):
        return f"{value:.0%}"
    if column in {
        "avg_success_efficiency",
        "success_weighted_efficiency",
        "avg_progress_rate",
    } and isinstance(value, float):
        return f"{value:.2f}"
    if column in {
        "avg_steps",
        "avg_reward",
        "avg_total_regret",
        "avg_final_distance",
        "avg_best_distance",
    } and isinstance(value, float):
        return f"{value:.1f}"
    text = format_cell(value)
    return text.replace("|", "\\|")


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FULL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict], path: Path) -> None:
    header = "| " + " | ".join(MARKDOWN_COLUMNS) + " |"
    divider = "| " + " | ".join("---" for _ in MARKDOWN_COLUMNS) + " |"
    lines = [header, divider]
    for row in rows:
        cells = [format_markdown_cell(column, row.get(column)) for column in MARKDOWN_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export experiment logs to CSV and Markdown tables")
    parser.add_argument("log_files", nargs="*", help="Experiment JSON logs or glob patterns")
    parser.add_argument("--all", action="store_true", help="Export all logs in logs/")
    parser.add_argument("--latest", action="store_true", help="Export only the latest experiment log")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Export exactly the checksum-verified logs selected by a run manifest",
    )
    parser.add_argument("--format", choices=["csv", "markdown", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=LOG_DIR / "exports")
    parser.add_argument("--stem", type=str, default=None, help="Output filename stem")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_paths, source_manifest = selected_logs(args)
    rows = []
    for path in log_paths:
        rows.extend(rows_from_log(path, load_log(path)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    outputs = []
    if args.format in {"csv", "both"}:
        csv_path = args.output_dir / f"{stem}.csv"
        write_csv(rows, csv_path)
        outputs.append(csv_path)
    if args.format in {"markdown", "both"}:
        md_path = args.output_dir / f"{stem}.md"
        write_markdown(rows, md_path)
        outputs.append(md_path)

    export_manifest_path = args.output_dir / f"{stem}_export_manifest.json"
    export_manifest = {
        "schema_version": "result_export_manifest_v1",
        "created_at_utc": utc_iso(utc_now()),
        "selection_mode": "run_manifest" if source_manifest else "exploratory",
        "source_run_manifest": (
            relative_artifact_path(args.manifest, export_manifest_path)
            if args.manifest
            else None
        ),
        "source_run_manifest_sha256": (
            sha256_file(args.manifest) if args.manifest else None
        ),
        "source_logs": [
            {
                "path": relative_artifact_path(path, export_manifest_path),
                "sha256": sha256_file(path),
            }
            for path in log_paths
        ],
        "outputs": [
            {
                "path": relative_artifact_path(path, export_manifest_path),
                "sha256": sha256_file(path),
            }
            for path in outputs
        ],
    }
    write_json(export_manifest_path, export_manifest)
    outputs.append(export_manifest_path)

    print(f"Exported {len(rows)} condition rows from {len(log_paths)} log file(s).")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
