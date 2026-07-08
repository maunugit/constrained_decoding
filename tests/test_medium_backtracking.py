"""Tests for the Medium Backtracking benchmark family."""

import pytest

from environment.puzzles.medium_backtracking import (
    MediumBacktrackingFlatPuzzle,
    MediumBacktrackingParamPuzzle,
    ROOMS,
)
from environment.solver import solve


@pytest.fixture(params=[MediumBacktrackingFlatPuzzle, MediumBacktrackingParamPuzzle])
def puzzle(request):
    return request.param()


@pytest.fixture
def initial_state(puzzle):
    return puzzle.create_initial_state()


class TestSharedStructure:
    def test_room_graph(self):
        assert set(ROOMS) == {"foyer", "kitchen", "courtyard", "study", "library", "gallery"}
        assert ROOMS["foyer"].connections == {
            "north": "kitchen",
            "east": "study",
            "south": "courtyard",
        }
        assert ROOMS["kitchen"].connections == {"south": "foyer"}
        assert ROOMS["courtyard"].connections == {"north": "foyer"}
        assert ROOMS["study"].connections == {"west": "foyer", "north": "library", "east": "gallery"}
        assert ROOMS["library"].connections == {"south": "study"}
        assert ROOMS["gallery"].connections == {"west": "study"}

    def test_variants_have_same_initial_state(self):
        flat = MediumBacktrackingFlatPuzzle().create_initial_state()
        param = MediumBacktrackingParamPuzzle().create_initial_state()
        assert flat == param

    def test_variants_have_same_optimal_length(self):
        assert len(MediumBacktrackingFlatPuzzle().optimal_sequence) == 8
        assert len(MediumBacktrackingParamPuzzle().optimal_sequence) == 8


class TestInitialState:
    def test_starts_in_foyer(self, initial_state):
        assert initial_state.player_room == "foyer"

    def test_required_key_and_goal_exist(self, initial_state):
        assert "key" in initial_state.room_objects["kitchen"]
        assert "diamond" in initial_state.room_objects["gallery"]

    def test_distractors_exist(self, initial_state):
        assert "candle" in initial_state.room_objects["foyer"]
        assert "coin" in initial_state.room_objects["courtyard"]
        assert "letter" in initial_state.room_objects["study"]
        assert "map" in initial_state.room_objects["library"]

    def test_locked_door_and_closed_case(self, initial_state):
        assert "gallery_locked" in initial_state.flags
        assert "case_closed" in initial_state.flags

    def test_goal_not_reached(self, puzzle, initial_state):
        assert puzzle.is_goal(initial_state) is False


class TestActionFormat:
    def test_flat_actions_use_underscores(self):
        puzzle = MediumBacktrackingFlatPuzzle()
        valid = puzzle.get_valid_actions(puzzle.create_initial_state())
        assert "move_north" in valid
        assert "take_candle" in valid
        assert "move north" not in valid

    def test_parameterized_actions_use_spaces(self):
        puzzle = MediumBacktrackingParamPuzzle()
        valid = puzzle.get_valid_actions(puzzle.create_initial_state())
        assert "move north" in valid
        assert "take candle" in valid
        assert "move_north" not in valid
        for action in valid:
            assert "_" not in action


class TestValidActions:
    def test_initial_actions_include_three_branches_and_distractor(self, puzzle, initial_state):
        valid = puzzle.get_valid_actions(initial_state)
        assert "look" in valid
        assert len(valid) == 5

    def test_gallery_is_blocked_before_unlock(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, puzzle.optimal_sequence[3])
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[5] not in valid
        assert puzzle.optimal_sequence[4] not in valid

    def test_unlock_available_only_in_study_with_key(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:4]:
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[4] in valid

    def test_case_must_open_before_diamond(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:6]:
            state, _, _ = puzzle.step(state, action)
        valid = puzzle.get_valid_actions(state)
        assert puzzle.optimal_sequence[6] in valid
        assert puzzle.optimal_sequence[7] not in valid

    def test_library_and_courtyard_are_dead_ends(self, puzzle, initial_state):
        courtyard_action = next(
            action for action in puzzle.get_valid_actions(initial_state) if "south" in action
        )
        courtyard_state, _, _ = puzzle.step(initial_state, courtyard_action)
        assert len([a for a in puzzle.get_valid_actions(courtyard_state) if "move" in a]) == 1

        state = initial_state
        state, _, _ = puzzle.step(state, puzzle.optimal_sequence[3])
        library_action = next(action for action in puzzle.get_valid_actions(state) if "north" in action)
        library_state, _, _ = puzzle.step(state, library_action)
        assert len([a for a in puzzle.get_valid_actions(library_state) if "move" in a]) == 1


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
        distractor = next(action for action in puzzle.get_valid_actions(initial_state) if "candle" in action)
        state, reward, done = puzzle.step(initial_state, distractor)
        assert "candle" in state.inventory
        assert reward == 0.0
        assert done is False

    def test_required_key_unlock_and_case_give_small_rewards(self, puzzle, initial_state):
        state = initial_state
        rewards = []
        for action in puzzle.optimal_sequence[:7]:
            state, reward, _ = puzzle.step(state, action)
            rewards.append(reward)
        assert rewards[1] == 0.1
        assert rewards[4] == 0.1
        assert rewards[6] == 0.1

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
        assert "diamond" in state.inventory
        assert total_reward == pytest.approx(1.3)


class TestObservation:
    def test_initial_observation_mentions_all_foyer_exits(self, puzzle, initial_state):
        obs = puzzle.get_observation(initial_state).lower()
        assert "north" in obs
        assert "east" in obs
        assert "south" in obs

    def test_kitchen_observation_makes_key_relevance_visible(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, puzzle.optimal_sequence[0])
        obs = puzzle.get_observation(state).lower()
        assert "key" in obs
        assert "gallery" in obs

    def test_study_observation_mentions_locked_gallery(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, puzzle.optimal_sequence[3])
        obs = puzzle.get_observation(state).lower()
        assert "locked" in obs
        assert "gallery" in obs
        assert "key" in obs

    def test_inventory_is_shown(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:2]:
            state, _, _ = puzzle.step(state, action)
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

    def test_distractor_does_not_reduce_distance(self, puzzle, initial_state):
        result = solve(puzzle)
        before = result.get_distance(initial_state)
        distractor = next(action for action in puzzle.get_valid_actions(initial_state) if "candle" in action)
        state, _, _ = puzzle.step(initial_state, distractor)
        after = result.get_distance(state)
        assert after == before
