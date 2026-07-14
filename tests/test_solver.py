"""Tests for the BFS solver."""

import pytest
from environment.solver import solve
from environment.puzzles.easy_linear import EasyLinearFlatPuzzle, EasyLinearParamPuzzle
from environment.puzzles.hard_planning import HardPlanningFlatPuzzle
from environment.puzzles.medium_backtracking import (
    MediumBacktrackingFlatPuzzle,
    MediumBacktrackingParamPuzzle,
)
from environment.puzzles.medium_branching import (
    MediumBranchingFlatPuzzle,
    MediumBranchingParamPuzzle,
)


@pytest.mark.parametrize(
    "PuzzleCls",
    [
        EasyLinearFlatPuzzle,
        EasyLinearParamPuzzle,
        MediumBranchingFlatPuzzle,
        MediumBranchingParamPuzzle,
        MediumBacktrackingFlatPuzzle,
        MediumBacktrackingParamPuzzle,
        HardPlanningFlatPuzzle,
    ],
)
class TestSolver:
    def test_initial_distance_matches_optimal(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        initial = puzzle.create_initial_state()
        assert result.get_distance(initial) == len(puzzle.optimal_sequence)

    def test_goal_distance_is_zero(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        # Walk to goal
        state = puzzle.create_initial_state()
        for action in puzzle.optimal_sequence:
            state, _, _ = puzzle.step(state, action)
        assert puzzle.is_goal(state)
        assert result.get_distance(state) == 0

    def test_policy_solves_puzzle(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        state = puzzle.create_initial_state()
        for _ in range(100):
            if puzzle.is_goal(state):
                break
            action = result.get_optimal_action(state)
            assert action is not None, "No policy for non-goal state"
            state, _, _ = puzzle.step(state, action)
        assert puzzle.is_goal(state)

    def test_policy_path_length_matches_distance(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        state = puzzle.create_initial_state()
        steps = 0
        for _ in range(100):
            if puzzle.is_goal(state):
                break
            action = result.get_optimal_action(state)
            state, _, _ = puzzle.step(state, action)
            steps += 1
        assert steps == len(puzzle.optimal_sequence)

    def test_distance_decreases_on_optimal_path(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        state = puzzle.create_initial_state()
        prev_dist = result.get_distance(state)
        for action in puzzle.optimal_sequence:
            state, _, _ = puzzle.step(state, action)
            dist = result.get_distance(state)
            assert dist == prev_dist - 1
            prev_dist = dist

    def test_look_does_not_change_distance(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        state = puzzle.create_initial_state()
        dist_before = result.get_distance(state)
        state_after, _, _ = puzzle.step(state, "look")
        dist_after = result.get_distance(state_after)
        assert dist_after == dist_before

    def test_puzzle_action_space_contains_every_reachable_valid_action(self, PuzzleCls):
        puzzle = PuzzleCls()
        result = solve(puzzle)
        action_space = set(puzzle.get_action_space())

        for state in result.state_map.values():
            assert set(puzzle.get_valid_actions(state)) <= action_space
