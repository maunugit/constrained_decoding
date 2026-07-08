"""Tests for the Hard Planning flat-action stress test."""

import pytest

from environment.puzzles.hard_planning import HardPlanningFlatPuzzle


@pytest.fixture
def puzzle():
    return HardPlanningFlatPuzzle()


@pytest.fixture
def initial_state(puzzle):
    return puzzle.create_initial_state()


class TestInitialState:
    def test_starts_in_entrance(self, initial_state):
        assert initial_state.player_room == "entrance"

    def test_required_keys_and_goal_exist(self, initial_state):
        assert "rusty_key" in initial_state.room_objects["entrance"]
        assert "silver_key" in initial_state.room_objects["cellar"]
        assert "crown" in initial_state.room_objects["throne_room"]

    def test_distractors_present(self, initial_state):
        assert "lantern" in initial_state.room_objects["cellar"]
        assert "gold_coin" in initial_state.room_objects["chapel"]
        assert "holy_water" in initial_state.room_objects["chapel"]
        assert "shield" in initial_state.room_objects["dungeon"]

    def test_both_doors_locked(self, initial_state):
        assert "cellar_locked" in initial_state.flags
        assert "throne_room_locked" in initial_state.flags

    def test_goal_not_reached(self, puzzle, initial_state):
        assert puzzle.is_goal(initial_state) is False


class TestValidActions:
    def test_entrance_actions(self, puzzle, initial_state):
        valid = puzzle.get_valid_actions(initial_state)
        assert "look" in valid
        assert "move_north" in valid
        assert "take_rusty_key" in valid

    def test_puzzle_name(self, puzzle):
        assert puzzle.name == "hard_planning_flat"

    def test_cant_enter_cellar_when_locked(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, "move_north")
        assert "move_east" not in puzzle.get_valid_actions(state)

    def test_can_unlock_cellar_with_key(self, puzzle, initial_state):
        state = initial_state
        state, _, _ = puzzle.step(state, "take_rusty_key")
        state, _, _ = puzzle.step(state, "move_north")
        assert "unlock_cellar" in puzzle.get_valid_actions(state)

    def test_can_unlock_throne_room_with_silver_key(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence[:8]:
            state, _, _ = puzzle.step(state, action)
        assert "unlock_throne_room" in puzzle.get_valid_actions(state)

    def test_dead_ends_have_distractors(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, "move_north")
        chapel, _, _ = puzzle.step(state, "move_west")
        chapel_actions = puzzle.get_valid_actions(chapel)
        assert "move_east" in chapel_actions
        assert "take_gold_coin" in chapel_actions
        assert "take_holy_water" in chapel_actions

        state, _, _ = puzzle.step(state, "move_north")
        dungeon, _, _ = puzzle.step(state, "move_west")
        dungeon_actions = puzzle.get_valid_actions(dungeon)
        assert "move_east" in dungeon_actions
        assert "take_shield" in dungeon_actions


class TestStep:
    def test_invalid_action_raises(self, puzzle, initial_state):
        with pytest.raises(ValueError):
            puzzle.step(initial_state, "take_crown")

    def test_look_no_change(self, puzzle, initial_state):
        new_state, reward, done = puzzle.step(initial_state, "look")
        assert new_state == initial_state
        assert reward == 0.0
        assert done is False

    def test_take_key_gives_reward(self, puzzle, initial_state):
        state, reward, done = puzzle.step(initial_state, "take_rusty_key")
        assert "rusty_key" in state.inventory
        assert reward == 0.1
        assert done is False

    def test_take_distractor_no_reward(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, "move_north")
        state, _, _ = puzzle.step(state, "move_west")
        state, reward, done = puzzle.step(state, "take_gold_coin")
        assert "gold_coin" in state.inventory
        assert reward == 0.0
        assert done is False

    def test_full_optimal_sequence_solves(self, puzzle, initial_state):
        state = initial_state
        for action in puzzle.optimal_sequence:
            assert action in puzzle.get_valid_actions(state)
            state, _, done = puzzle.step(state, action)
        assert done is True
        assert puzzle.is_goal(state)
        assert "crown" in state.inventory


class TestOptimalSequence:
    def test_optimal_length(self, puzzle):
        assert len(puzzle.optimal_sequence) == 11

    def test_same_actions_same_result(self, puzzle):
        state_1 = puzzle.create_initial_state()
        for action in puzzle.optimal_sequence:
            state_1, _, _ = puzzle.step(state_1, action)

        state_2 = puzzle.create_initial_state()
        for action in puzzle.optimal_sequence:
            state_2, _, _ = puzzle.step(state_2, action)

        assert state_1 == state_2


class TestObservation:
    def test_entrance_shows_key(self, puzzle, initial_state):
        obs = puzzle.get_observation(initial_state).lower()
        assert "rusty" in obs
        assert "key" in obs

    def test_locked_doors_are_described(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, "move_north")
        obs = puzzle.get_observation(state).lower()
        assert "locked" in obs
        assert "cellar" in obs

        state, _, _ = puzzle.step(state, "move_north")
        state, _, _ = puzzle.step(state, "move_north")
        obs = puzzle.get_observation(state).lower()
        assert "locked" in obs
        assert "throne" in obs or "door" in obs

    def test_inventory_is_shown(self, puzzle, initial_state):
        state, _, _ = puzzle.step(initial_state, "take_rusty_key")
        obs = puzzle.get_observation(state).lower()
        assert "carrying" in obs
        assert "rusty_key" in obs
