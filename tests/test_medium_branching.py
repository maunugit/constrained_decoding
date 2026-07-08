"""Tests for the Medium Branching benchmark family."""

import pytest

from environment.puzzles.medium_branching import (
    MediumBranchingFlatPuzzle,
    MediumBranchingParamPuzzle,
    ROOMS,
)
from environment.solver import solve


@pytest.fixture(params=[MediumBranchingFlatPuzzle, MediumBranchingParamPuzzle])
def puzzle(request):
    return request.param()


@pytest.fixture
def initial_state(puzzle):
    return puzzle.create_initial_state()


class TestSharedStructure:
    def test_room_graph(self):
        assert set(ROOMS) == {"foyer", "garden", "library", "armory", "vault"}
        assert ROOMS["foyer"].connections == {"north": "garden", "east": "library"}
        assert ROOMS["garden"].connections == {"south": "foyer"}
        assert ROOMS["library"].connections == {"west": "foyer", "north": "armory"}
        assert ROOMS["armory"].connections == {"south": "library", "east": "vault"}
        assert ROOMS["vault"].connections == {"west": "armory"}

    def test_variants_have_same_initial_state(self):
        flat = MediumBranchingFlatPuzzle().create_initial_state()
        param = MediumBranchingParamPuzzle().create_initial_state()
        assert flat == param

    def test_variants_have_same_optimal_length(self):
        assert len(MediumBranchingFlatPuzzle().optimal_sequence) == 7
        assert len(MediumBranchingParamPuzzle().optimal_sequence) == 7


class TestInitialState:
    def test_starts_in_foyer(self, initial_state):
        assert initial_state.player_room == "foyer"

    def test_required_scroll_and_goal_gem_exist(self, initial_state):
        assert "scroll" in initial_state.room_objects["library"]
        assert "gem" in initial_state.room_objects["vault"]

    def test_distractors_exist(self, initial_state):
        assert "torch" in initial_state.room_objects["foyer"]
        assert "coin" in initial_state.room_objects["garden"]
        assert "sword" in initial_state.room_objects["armory"]

    def test_gate_and_pedestal_start_closed(self, initial_state):
        assert "gate_locked" in initial_state.flags
        assert "pedestal_closed" in initial_state.flags

    def test_goal_not_reached(self, puzzle, initial_state):
        assert puzzle.is_goal(initial_state) is False


class TestActionFormat:
    def test_flat_actions_use_underscores(self):
        puzzle = MediumBranchingFlatPuzzle()
        valid = puzzle.get_valid_actions(puzzle.create_initial_state())
        assert "move_east" in valid
        assert "take_torch" in valid
        assert "move east" not in valid

    def test_parameterized_actions_use_spaces(self):
        puzzle = MediumBranchingParamPuzzle()
        valid = puzzle.get_valid_actions(puzzle.create_initial_state())
        assert "move east" in valid
        assert "take torch" in valid
        assert "move_east" not in valid
        for action in valid:
            assert "_" not in action


class TestValidActions:
    def test_initial_actions_include_branch_and_distractor(self, puzzle, initial_state):
        valid = puzzle.get_valid_actions(initial_state)
        assert "look" in valid
        assert len(valid) == 4

    def test_garden_is_dead_end_with_coin_distractor(self, puzzle, initial_state):
        garden_action = next(
            action for action in puzzle.get_valid_actions(initial_state) if "north" in action
        )
        state, _, _ = puzzle.step(initial_state, garden_action)
        valid = puzzle.get_valid_actions(state)
        assert len([action for action in valid if "move" in action]) == 1
        assert any("coin" in action for action in valid)

    def test_gate_requires_scroll(self, puzzle, initial_state):
        state = initial_state
        # Move to vault without taking the scroll.
        for action in (puzzle.optimal_sequence[0], puzzle.optimal_sequence[2], puzzle.optimal_sequence[3]):
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[4] not in valid
        assert puzzle.optimal_sequence[-1] not in valid

    def test_gate_action_available_with_scroll_in_vault(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:4]:
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[4] in valid

    def test_pedestal_must_open_before_gem(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:5]:
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[5] in valid
        assert puzzle.optimal_sequence[6] not in valid


class TestStep:
    def test_invalid_action_raises(self, puzzle, initial_state):
        with pytest.raises(ValueError):
            puzzle.step(initial_state, puzzle.optimal_sequence[-1])

    def test_look_no_change(self, puzzle, initial_state):
        new_state, reward, done = puzzle.step(initial_state, "look")
        assert new_state == initial_state
        assert reward == 0.0
        assert done is False

    def test_distractor_actions_are_legal_but_unrewarded(self, puzzle, initial_state):
        distractor = next(action for action in puzzle.get_valid_actions(initial_state) if "torch" in action)
        state, reward, done = puzzle.step(initial_state, distractor)
        assert "torch" in state.inventory
        assert reward == 0.0
        assert done is False

    def test_scroll_gate_and_pedestal_give_small_rewards(self, puzzle, initial_state):
        state = initial_state
        rewards = []
        for action in puzzle.optimal_sequence[:6]:
            state, reward, _ = puzzle.step(state, action)
            rewards.append(reward)
        assert rewards[1] == 0.1
        assert rewards[4] == 0.1
        assert rewards[5] == 0.1

    def test_full_optimal_sequence_solves(self, puzzle, initial_state):
        state = initial_state
        done = False
        total_reward = 0.0
        for action in puzzle.optimal_sequence:
            assert action in puzzle.get_valid_actions(state)
            state, reward, done = puzzle.step(state, action)
            total_reward += reward
        assert done is True
        assert puzzle.is_goal(state)
        assert "gem" in state.inventory
        assert total_reward == pytest.approx(1.3)


class TestObservation:
    def test_initial_observation_mentions_torch_and_exits(self, puzzle, initial_state):
        obs = puzzle.get_observation(initial_state).lower()
        assert "torch" in obs
        assert "north" in obs
        assert "east" in obs

    def test_vault_observation_mentions_locked_gate(self, puzzle, initial_state):
        state = initial_state
        for action in (puzzle.optimal_sequence[0], puzzle.optimal_sequence[2], puzzle.optimal_sequence[3]):
            state, _, _ = puzzle.step(state, action)
        obs = puzzle.get_observation(state).lower()
        assert "locked" in obs
        assert "gate" in obs

    def test_inventory_is_shown(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:2]:
            state, _, _ = puzzle.step(state, action)
        obs = puzzle.get_observation(state).lower()
        assert "carrying" in obs
        assert "scroll" in obs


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

    def test_distractor_does_not_reduce_distance(self, puzzle, initial_state):
        result = solve(puzzle)
        before = result.get_distance(initial_state)
        distractor = next(action for action in puzzle.get_valid_actions(initial_state) if "torch" in action)
        state, _, _ = puzzle.step(initial_state, distractor)
        after = result.get_distance(state)
        assert after == before
