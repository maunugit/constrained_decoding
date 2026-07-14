"""Tests for the Moderate Legality benchmark family."""

import pytest

from environment.benchmark_snapshot import build_puzzle_snapshot
from environment.puzzles.moderate_legality import (
    ModerateLegalityFlatPuzzle,
    ModerateLegalityParamPuzzle,
    ROOMS,
)
from environment.solver import solve


@pytest.fixture(params=[ModerateLegalityFlatPuzzle, ModerateLegalityParamPuzzle])
def puzzle(request):
    return request.param()


@pytest.fixture
def initial_state(puzzle):
    return puzzle.create_initial_state()


def apply_actions(puzzle, state, actions):
    for action in actions:
        state, _reward, _done = puzzle.step(state, action)
    return state


class TestSharedStructure:
    def test_room_graph_is_foyer_with_three_branches(self):
        assert set(ROOMS) == {"foyer", "study", "workshop", "garden"}
        assert ROOMS["foyer"].connections == {
            "north": "study",
            "east": "workshop",
            "south": "garden",
        }
        assert ROOMS["study"].connections == {"south": "foyer"}
        assert ROOMS["workshop"].connections == {"west": "foyer"}
        assert ROOMS["garden"].connections == {"north": "foyer"}

    def test_variants_have_identical_initial_state(self):
        assert (
            ModerateLegalityFlatPuzzle().create_initial_state()
            == ModerateLegalityParamPuzzle().create_initial_state()
        )

    def test_variants_have_matched_semantic_action_content(self):
        flat = ModerateLegalityFlatPuzzle()
        param = ModerateLegalityParamPuzzle()
        assert [action.replace("_", " ") for action in flat.optimal_sequence] == (
            param.optimal_sequence
        )
        assert {action.replace("_", " ") for action in flat.get_action_space()} == set(
            param.get_action_space()
        )

    def test_variants_follow_identical_optimal_state_trajectory(self):
        flat = ModerateLegalityFlatPuzzle()
        param = ModerateLegalityParamPuzzle()
        flat_state = flat.create_initial_state()
        param_state = param.create_initial_state()

        for flat_action, param_action in zip(
            flat.optimal_sequence, param.optimal_sequence, strict=True
        ):
            flat_state, flat_reward, flat_done = flat.step(flat_state, flat_action)
            param_state, param_reward, param_done = param.step(param_state, param_action)
            assert flat_state == param_state
            assert flat_reward == param_reward
            assert flat_done == param_done


class TestInitialStateAndRepresentation:
    def test_required_objects_and_closed_dependencies_exist(self, initial_state):
        assert "crowbar" in initial_state.room_objects["workshop"]
        assert "key" in initial_state.room_objects["study"]
        assert "treasure" in initial_state.room_objects["foyer"]
        assert initial_state.flags == frozenset(
            {"cabinet_closed", "chest_locked", "chest_closed"}
        )

    def test_flat_actions_use_full_underscore_rendering(self):
        puzzle = ModerateLegalityFlatPuzzle()
        assert "use_crowbar_on_cabinet" in puzzle.get_action_space()
        assert "use_key_on_chest" in puzzle.get_action_space()
        assert "use crowbar on cabinet" not in puzzle.get_action_space()

    def test_parameterized_actions_use_full_space_rendering(self):
        puzzle = ModerateLegalityParamPuzzle()
        assert "use crowbar on cabinet" in puzzle.get_action_space()
        assert "use key on chest" in puzzle.get_action_space()
        assert "use_crowbar_on_cabinet" not in puzzle.get_action_space()
        assert all("_" not in action for action in puzzle.get_action_space())


class TestLegalityPressure:
    def test_premature_actions_are_canonical_but_initially_illegal(
        self, puzzle, initial_state
    ):
        action_space = puzzle.get_action_space()
        initial_valid = puzzle.get_valid_actions(initial_state)
        premature = puzzle.optimal_sequence[4:6] + puzzle.optimal_sequence[7:]

        for action in premature:
            assert action in action_space
            assert action not in initial_valid
            with pytest.raises(ValueError):
                puzzle.step(initial_state, action)

    def test_initial_state_has_three_legal_branches(self, puzzle, initial_state):
        valid = puzzle.get_valid_actions(initial_state)
        assert len([action for action in valid if action.startswith("move")]) == 3
        assert len(valid) == 5  # look, three moves, and the candle distractor

    def test_cabinet_requires_crowbar_and_correct_location(self, puzzle, initial_state):
        use_crowbar = puzzle.optimal_sequence[4]

        study_without_tool = apply_actions(
            puzzle, initial_state, [puzzle.optimal_sequence[3]]
        )
        assert use_crowbar not in puzzle.get_valid_actions(study_without_tool)

        foyer_with_tool = apply_actions(
            puzzle, initial_state, puzzle.optimal_sequence[:3]
        )
        assert use_crowbar not in puzzle.get_valid_actions(foyer_with_tool)

        study_with_tool, _, _ = puzzle.step(
            foyer_with_tool, puzzle.optimal_sequence[3]
        )
        assert use_crowbar in puzzle.get_valid_actions(study_with_tool)

    def test_key_requires_open_cabinet(self, puzzle, initial_state):
        state = apply_actions(puzzle, initial_state, puzzle.optimal_sequence[:4])
        assert puzzle.optimal_sequence[5] not in puzzle.get_valid_actions(state)
        state, _, _ = puzzle.step(state, puzzle.optimal_sequence[4])
        assert puzzle.optimal_sequence[5] in puzzle.get_valid_actions(state)

    def test_chest_actions_unlock_in_sequence(self, puzzle, initial_state):
        state = apply_actions(puzzle, initial_state, puzzle.optimal_sequence[:7])
        unlock, open_chest, take_treasure = puzzle.optimal_sequence[7:]

        assert unlock in puzzle.get_valid_actions(state)
        assert open_chest not in puzzle.get_valid_actions(state)
        assert take_treasure not in puzzle.get_valid_actions(state)

        state, _, _ = puzzle.step(state, unlock)
        assert open_chest in puzzle.get_valid_actions(state)
        assert take_treasure not in puzzle.get_valid_actions(state)

        state, _, _ = puzzle.step(state, open_chest)
        assert take_treasure in puzzle.get_valid_actions(state)

    def test_garden_is_legal_but_unproductive(self, puzzle, initial_state):
        garden_action = next(
            action for action in puzzle.get_valid_actions(initial_state) if "south" in action
        )
        garden_state, reward, done = puzzle.step(initial_state, garden_action)
        assert garden_state.player_room == "garden"
        assert reward == 0.0
        assert done is False
        assert len(
            [a for a in puzzle.get_valid_actions(garden_state) if a.startswith("move")]
        ) == 1


class TestExecutionAndObservation:
    def test_full_optimal_sequence_solves_in_ten_steps(self, puzzle, initial_state):
        assert len(puzzle.optimal_sequence) == 10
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
        assert total_reward == pytest.approx(1.5)

    def test_observations_explain_dependencies_without_giving_trajectory(
        self, puzzle, initial_state
    ):
        initial_obs = puzzle.get_observation(initial_state).lower()
        assert "treasure chest is locked" in initial_obs
        assert "requires a key" in initial_obs
        assert "crowbar" not in initial_obs

        workshop = apply_actions(
            puzzle, initial_state, [puzzle.optimal_sequence[0]]
        )
        assert "crowbar" in puzzle.get_observation(workshop).lower()

        study = apply_actions(
            puzzle, initial_state, [puzzle.optimal_sequence[3]]
        )
        study_obs = puzzle.get_observation(study).lower()
        assert "cabinet" in study_obs
        assert "suitable tool" in study_obs
        assert "move east" not in study_obs


class TestSolverAndSnapshot:
    def test_bfs_confirms_declared_optimum(self, puzzle):
        result = solve(puzzle)
        assert result.get_distance(puzzle.create_initial_state()) == 10

    def test_wrong_branch_increases_solver_distance(self, puzzle, initial_state):
        result = solve(puzzle)
        garden_action = next(
            action for action in puzzle.get_valid_actions(initial_state) if "south" in action
        )
        garden_state, _, _ = puzzle.step(initial_state, garden_action)
        assert result.get_distance(garden_state) == 11

    def test_snapshot_contains_complete_action_language(self, puzzle):
        snapshot = build_puzzle_snapshot(puzzle)
        assert snapshot["puzzle_name"] == puzzle.name
        assert snapshot["optimal_sequence"] == puzzle.optimal_sequence
        assert snapshot["action_space"] == puzzle.get_action_space()
        assert snapshot["fingerprint_sha256"]
