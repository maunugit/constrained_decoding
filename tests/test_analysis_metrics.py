"""Regression tests for thesis-facing secondary metrics."""

import pytest

from analyze import (
    check_determinism,
    decision_quality,
    decision_quality_summary,
    detect_loops,
    loop_summary,
    solver_episode_metrics,
)
from environment.puzzles.easy_linear import EasyLinearFlatPuzzle
from environment.solver import solve


def make_step(
    raw_output,
    action_taken,
    *,
    observation="same state",
    valid_actions=None,
    parsed_action=None,
):
    if parsed_action is None and action_taken is not None:
        parsed_action = action_taken
    return {
        "observation": observation,
        "valid_actions": valid_actions or ["look", "a", "b"],
        "raw_output": raw_output,
        "parsed_action": parsed_action,
        "action_taken": action_taken,
    }


def make_episode(steps, *, success=False):
    return {
        "success": success,
        "total_steps": len(steps),
        "parse_failures": 0,
        "illegal_actions": 0,
        "steps": steps,
    }


def test_failed_short_episode_has_no_efficiency_and_cannot_be_optimal():
    optimal = ["a", "b", "c", "d", "e", "f"]
    episode = make_episode([
        make_step("a", "a"),
        make_step("b", "b"),
        make_step("c", "c"),
    ])

    quality = decision_quality(episode, optimal)

    assert quality["success_efficiency"] is None
    assert quality["success_weighted_efficiency"] == 0.0
    assert quality["excess_steps_on_success"] is None
    assert quality["is_optimal"] is False


def test_invalid_attempt_prevents_optimal_classification_and_reduces_efficiency():
    optimal = ["a", "b", "c"]
    episode = make_episode(
        [
            make_step("a", "a"),
            make_step("illegal", None, parsed_action="illegal"),
            make_step("b", "b"),
            make_step("c", "c"),
        ],
        success=True,
    )

    quality = decision_quality(episode, optimal)

    assert quality["invalid_attempts"] == 1
    assert quality["success_efficiency"] == pytest.approx(3 / 4)
    assert quality["excess_steps_on_success"] == 1
    assert quality["is_optimal"] is False


def test_summary_separates_success_conditioned_and_success_weighted_efficiency():
    optimal = ["a", "b", "c"]
    successful = make_episode(
        [make_step("a", "a"), make_step("b", "b"), make_step("c", "c")],
        success=True,
    )
    failed = make_episode([make_step("a", "a")])
    condition = {"episodes": [successful, failed]}

    summary = decision_quality_summary(condition, optimal)

    assert summary["avg_success_efficiency"] == 1.0
    assert summary["success_weighted_efficiency"] == 0.5
    assert summary["optimal_rate"] == 0.5


def test_success_shorter_than_verified_optimum_is_rejected():
    episode = make_episode([make_step("a", "a")], success=True)
    with pytest.raises(ValueError, match="shorter"):
        decision_quality(episode, ["a", "b"])


def test_alternating_loop_uses_one_bounded_non_overlapping_interval():
    actions = list("abababab")
    episode = make_episode([make_step(action, action) for action in actions])
    condition = {"episodes": [episode]}

    intervals = detect_loops(episode)
    summary = loop_summary(condition)

    assert intervals == [{
        "start_step": 3,
        "end_step": 8,
        "length": 6,
        "first_seen_steps": [1, 2, 1, 2, 1, 2],
    }]
    assert summary["total_loop_intervals"] == 1
    assert summary["repeated_state_attempt_steps"] == 6
    assert summary["repeated_state_attempt_steps"] <= episode["total_steps"]


def test_repeated_single_illegal_attempt_is_detected_as_loop():
    episode = make_episode([
        make_step("move_east", None, parsed_action=None)
        for _ in range(5)
    ])

    summary = loop_summary({"episodes": [episode]})

    assert summary["state_attempt_loop_rate"] == 1.0
    assert summary["repeated_state_attempt_steps"] == 4
    assert summary["repeated_state_attempt_step_rate"] == pytest.approx(0.8)


def test_same_action_in_different_states_is_not_a_loop():
    episode = make_episode([
        make_step("move_north", "move_north", observation=f"room {i}")
        for i in range(4)
    ])
    assert detect_loops(episode) == []


def test_trajectory_diversity_includes_invalid_attempt_positions():
    illegal = make_step("move_east", None, parsed_action="move_east")
    legal = make_step("look", "look")
    condition = {
        "episodes": [
            make_episode([illegal, legal]),
            make_episode([legal, illegal]),
        ]
    }

    diversity = check_determinism(condition)

    assert diversity["unique_attempt_trajectories"] == 2
    assert diversity["all_attempt_trajectories_identical"] is False


def test_single_episode_cannot_establish_identical_trajectory_behavior():
    condition = {"episodes": [make_episode([make_step("look", "look")])]}
    diversity = check_determinism(condition)
    assert diversity["unique_attempt_trajectories"] == 1
    assert diversity["all_attempt_trajectories_identical"] is None


def test_solver_metrics_report_final_and_best_distance_for_failed_progress():
    puzzle = EasyLinearFlatPuzzle()
    solver = solve(puzzle)
    steps = []
    state = puzzle.create_initial_state()
    for action in puzzle.optimal_sequence[:2]:
        steps.append(make_step(
            action,
            action,
            observation=puzzle.get_observation(state),
            valid_actions=puzzle.get_valid_actions(state),
        ))
        state, _, _ = puzzle.step(state, action)
    episode = make_episode(steps)

    metrics = solver_episode_metrics(episode, puzzle, solver)

    assert metrics["initial_distance"] == 6
    assert metrics["final_distance"] == 4
    assert metrics["best_distance"] == 4
    assert metrics["final_distance_reduction"] == 2
    assert metrics["best_distance_reduction"] == 2
    assert metrics["first_suboptimal_step"] is None
    assert metrics["is_policy_perfect"] is False


def test_attempt_entropy_includes_invalid_attempts_but_is_labeled_as_diversity():
    puzzle = EasyLinearFlatPuzzle()
    solver = solve(puzzle)
    initial = puzzle.create_initial_state()
    observation = puzzle.get_observation(initial)
    valid_actions = puzzle.get_valid_actions(initial)
    episode = make_episode([
        make_step(
            "move_east",
            None,
            observation=observation,
            valid_actions=valid_actions,
            parsed_action="move_east",
        ),
        make_step(
            "look",
            "look",
            observation=observation,
            valid_actions=valid_actions,
        ),
    ])

    metrics = solver_episode_metrics(episode, puzzle, solver)

    assert metrics["attempt_entropy"] == pytest.approx(1.0)
