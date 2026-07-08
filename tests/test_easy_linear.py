"""Tests for the Easy Linear benchmark family."""

import pytest

from environment.puzzles.easy_linear import (
    EasyLinearFlatPuzzle,
    EasyLinearParamPuzzle,
    ROOMS,
)
from environment.solver import solve


@pytest.fixture(params=[EasyLinearFlatPuzzle, EasyLinearParamPuzzle])
def puzzle(request):
    return request.param()


@pytest.fixture
def initial_state(puzzle):
    return puzzle.create_initial_state()


class TestSharedStructure:
    def test_room_graph(self):
        assert set(ROOMS) == {"antechamber", "passage", "vault"}
        assert ROOMS["antechamber"].connections == {"north": "passage"}
        assert ROOMS["passage"].connections == {"south": "antechamber", "east": "vault"}
        assert ROOMS["vault"].connections == {"west": "passage"}

    def test_variants_have_same_initial_state(self):
        flat = EasyLinearFlatPuzzle().create_initial_state()
        param = EasyLinearParamPuzzle().create_initial_state()
        assert flat == param

    def test_variants_have_same_optimal_length(self):
        assert len(EasyLinearFlatPuzzle().optimal_sequence) == 6
        assert len(EasyLinearParamPuzzle().optimal_sequence) == 6


class TestInitialState:
    def test_starts_in_antechamber(self, initial_state):
        assert initial_state.player_room == "antechamber"

    def test_empty_inventory(self, initial_state):
        assert initial_state.inventory == frozenset()

    def test_key_and_chest_locations(self, initial_state):
        assert "key" in initial_state.room_objects["antechamber"]
        assert "chest" in initial_state.room_objects["vault"]

    def test_chest_starts_locked_and_closed(self, initial_state):
        assert "chest_locked" in initial_state.flags
        assert "chest_closed" in initial_state.flags

    def test_goal_not_reached(self, puzzle, initial_state):
        assert puzzle.is_goal(initial_state) is False


class TestActionFormat:
    def test_flat_actions_use_underscores(self):
        puzzle = EasyLinearFlatPuzzle()
        valid = puzzle.get_valid_actions(puzzle.create_initial_state())
        assert "take_key" in valid
        assert "move_north" in valid
        assert "take key" not in valid

    def test_parameterized_actions_use_spaces(self):
        puzzle = EasyLinearParamPuzzle()
        valid = puzzle.get_valid_actions(puzzle.create_initial_state())
        assert "take key" in valid
        assert "move north" in valid
        assert "take_key" not in valid
        for action in valid:
            assert "_" not in action


class TestValidActions:
    def test_initial_actions(self, puzzle, initial_state):
        valid = puzzle.get_valid_actions(initial_state)
        assert "look" in valid
        assert len(valid) == 3

    def test_goal_room_locked_actions(self, puzzle, initial_state):
        move_north, move_east = puzzle.optimal_sequence[1], puzzle.optimal_sequence[2]
        state, _, _ = puzzle.step(initial_state, move_north)
        state, _, _ = puzzle.step(state, move_east)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[3] not in valid
        assert puzzle.optimal_sequence[-1] not in valid

    def test_unlock_available_with_key_in_vault(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:3]:
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[3] in valid

    def test_treasure_available_after_unlock_and_open(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:-1]:
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[-1] in valid


class TestStep:
    def test_invalid_action_raises(self, puzzle, initial_state):
        with pytest.raises(ValueError):
            puzzle.step(initial_state, puzzle.optimal_sequence[-1])

    def test_look_no_change(self, puzzle, initial_state):
        new_state, reward, done = puzzle.step(initial_state, "look")
        assert new_state == initial_state
        assert reward == 0.0
        assert done is False

    def test_take_key_gives_small_reward(self, puzzle, initial_state):
        state, reward, done = puzzle.step(initial_state, puzzle.optimal_sequence[0])
        assert "key" in state.inventory
        assert "key" not in state.room_objects["antechamber"]
        assert reward == 0.1
        assert done is False

    def test_full_optimal_sequence_solves(self, puzzle, initial_state):
        state = initial_state
        total_reward = 0.0
        done = False
        for action in puzzle.optimal_sequence:
            assert action in puzzle.get_valid_actions(state)
            state, reward, done = puzzle.step(state, action)
            total_reward += reward
        assert done is True
        assert puzzle.is_goal(state)
        assert "treasure" in state.inventory
        assert total_reward == pytest.approx(1.3)


class TestObservation:
    def test_initial_observation_mentions_key_and_exit(self, puzzle, initial_state):
        obs = puzzle.get_observation(initial_state).lower()
        assert "key" in obs
        assert "north" in obs

    def test_vault_observation_mentions_locked_chest(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[1:3]:
            state, _, _ = puzzle.step(state, action)
        obs = puzzle.get_observation(state).lower()
        assert "locked" in obs
        assert "chest" in obs

    def test_inventory_is_shown(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, puzzle.optimal_sequence[0])
        obs = puzzle.get_observation(state).lower()
        assert "carrying" in obs
        assert "key" in obs


class TestSolver:
    def test_initial_distance_matches_optimal_length(self, puzzle):
        result = solve(puzzle)
        assert result.get_distance(puzzle.create_initial_state()) == len(puzzle.optimal_sequence)

    def test_policy_solves_puzzle(self, puzzle):
        result = solve(puzzle)
        state = puzzle.create_initial_state()
        steps = 0
        while not puzzle.is_goal(state):
            action = result.get_optimal_action(state)
            assert action is not None
            state, _, _ = puzzle.step(state, action)
            steps += 1
        assert steps == len(puzzle.optimal_sequence)
