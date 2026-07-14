"""Tests for explicit generation settings and per-episode sampler control."""

import random

import pytest

from agents.base import Agent, AgentResult
from agents.constrained import ChoiceAgent
from agents.game_loop import run_episode
from agents.unconstrained import UnconstrainedAgent
from config import GENERATION_VERSION, LOCAL_GENERATION_SETTINGS
from environment.puzzles.easy_linear import EasyLinearFlatPuzzle
from run_experiment import (
    MAX_EXPLICIT_SEED,
    build_episode_seed_schedule,
    resolve_puzzle_selection,
    run_condition,
    runtime_metadata,
)


class FakeLlama:
    def __init__(self):
        self.seeds = []

    def set_seed(self, seed):
        self.seeds.append(seed)


class FakeGenerator:
    def __init__(self, output="look"):
        self.output = output
        self.calls = []

    def __call__(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return self.output


class SeedDrivenAgent(Agent):
    """Small deterministic stand-in for testing episode seed boundaries."""

    def __init__(self):
        self.rng = random.Random()
        self.reset_seeds = []

    def act(self, observation, valid_actions, action_space=None):
        del observation, action_space
        action = self.rng.choice(valid_actions)
        return AgentResult(
            raw_output=action,
            parsed_action=action,
            was_legal=True,
            parse_method="exact",
            was_exact=True,
        )

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        if seed is not None:
            self.rng.seed(seed)


def test_episode_seed_schedule_is_explicit_and_deterministic():
    assert build_episode_seed_schedule(123, 4) == [123, 124, 125, 126]
    assert build_episode_seed_schedule(MAX_EXPLICIT_SEED, 2) == [MAX_EXPLICIT_SEED, 0]


@pytest.mark.parametrize(
    "selection, expected_names",
    [
        ("easy_linear", ["easy_linear_flat", "easy_linear_param"]),
        (
            "medium_branching",
            ["medium_branching_flat", "medium_branching_param"],
        ),
        (
            "medium_backtracking",
            ["medium_backtracking_flat", "medium_backtracking_param"],
        ),
        (
            "moderate_legality",
            ["moderate_legality_flat", "moderate_legality_param"],
        ),
        ("hard_planning", ["hard_planning_flat"]),
        ("easy_linear_flat", ["easy_linear_flat"]),
    ],
)
def test_puzzle_selection_supports_families_and_single_renderings(
    selection, expected_names
):
    assert [puzzle.name for puzzle in resolve_puzzle_selection(selection)] == expected_names


def test_puzzle_selection_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown puzzle or family"):
        resolve_puzzle_selection("unknown")


@pytest.mark.parametrize("base_seed", [-1, MAX_EXPLICIT_SEED + 1])
def test_episode_seed_schedule_rejects_llama_sentinel_or_invalid_seed(base_seed):
    with pytest.raises(ValueError):
        build_episode_seed_schedule(base_seed, 1)


def test_episode_seed_makes_trajectory_independent_of_prior_episode_order():
    puzzle = EasyLinearFlatPuzzle()
    agent = SeedDrivenAgent()

    first = run_episode(agent, puzzle, max_steps=8, seed=44)
    run_episode(agent, puzzle, max_steps=8, seed=999)
    repeated = run_episode(agent, puzzle, max_steps=8, seed=44)

    first_actions = [step.action_taken for step in first.steps]
    repeated_actions = [step.action_taken for step in repeated.steps]
    assert first_actions == repeated_actions
    assert first.episode_seed == repeated.episode_seed == 44


def test_run_condition_uses_and_logs_the_supplied_episode_schedule():
    schedule = [10, 20, 30]
    first_condition = run_condition(
        SeedDrivenAgent(),
        "seed_test_a",
        EasyLinearFlatPuzzle(),
        num_episodes=3,
        max_steps=1,
        episode_seeds=schedule,
    )
    second_condition = run_condition(
        SeedDrivenAgent(),
        "seed_test_b",
        EasyLinearFlatPuzzle(),
        num_episodes=3,
        max_steps=1,
        episode_seeds=schedule,
    )

    assert first_condition["episode_seeds"] == second_condition["episode_seeds"] == schedule
    assert [
        episode["episode_seed"] for episode in first_condition["episodes"]
    ] == schedule
    assert [
        episode["steps"][0]["action_taken"]
        for episode in first_condition["episodes"]
    ] == [
        episode["steps"][0]["action_taken"]
        for episode in second_condition["episodes"]
    ]


def test_unconstrained_agent_resets_llama_and_passes_all_generation_settings():
    llm = FakeLlama()
    generator = FakeGenerator()
    agent = UnconstrainedAgent.__new__(UnconstrainedAgent)
    agent.llm = llm
    agent.generator = generator
    agent.recent_actions = []

    agent.reset(seed=77)
    agent.act("Room.", ["look"], ["look"])

    assert llm.seeds == [77]
    assert generator.calls[0][1] == LOCAL_GENERATION_SETTINGS


@pytest.mark.parametrize("scope", ["canonical", "state_valid"])
def test_choice_scopes_use_same_generation_settings(monkeypatch, scope):
    llm = FakeLlama()
    generator = FakeGenerator()
    agent = ChoiceAgent.__new__(ChoiceAgent)
    agent.llm = llm
    agent.model = object()
    agent.scope = scope
    agent.recent_actions = []
    monkeypatch.setattr("agents.constrained.outlines.Generator", lambda *_args: generator)

    agent.reset(seed=88)
    agent.act("Room.", ["look"], ["look"])

    assert llm.seeds == [88]
    assert generator.calls[0][1] == LOCAL_GENERATION_SETTINGS


@pytest.mark.parametrize(
    "scope, expected_actions",
    [
        ("canonical", ["look", "move_north", "move_east"]),
        ("state_valid", ["look", "move_north"]),
    ],
)
def test_choice_scope_selects_the_intended_constraint_set(
    monkeypatch, scope, expected_actions
):
    captured_output_types = []
    generator = FakeGenerator(output="look")

    def capture_generator(_model, output_type):
        captured_output_types.append(output_type)
        return generator

    agent = ChoiceAgent.__new__(ChoiceAgent)
    agent.llm = FakeLlama()
    agent.model = object()
    agent.scope = scope
    agent.recent_actions = []
    monkeypatch.setattr("agents.constrained.outlines.Generator", capture_generator)

    agent.act(
        "Room.",
        valid_actions=["look", "move_north"],
        action_space=["look", "move_north", "move_east"],
    )

    assert captured_output_types[0].items == expected_actions


def test_canonical_choice_requires_puzzle_wide_action_space():
    agent = ChoiceAgent.__new__(ChoiceAgent)
    agent.llm = FakeLlama()
    agent.model = object()
    agent.scope = "canonical"
    agent.recent_actions = []

    with pytest.raises(ValueError, match="puzzle-wide action_space"):
        agent.act("Room.", ["look"], action_space=None)


def test_canonical_choice_output_can_be_classified_as_state_illegal(monkeypatch):
    agent = ChoiceAgent.__new__(ChoiceAgent)
    agent.llm = FakeLlama()
    agent.model = object()
    agent.scope = "canonical"
    agent.recent_actions = []
    monkeypatch.setattr(
        "agents.constrained.outlines.Generator",
        lambda *_args: FakeGenerator(output="move_east"),
    )

    result = run_episode(agent, EasyLinearFlatPuzzle(), max_steps=1)

    assert result.parseable_actions == 1
    assert result.parse_failures == 0
    assert result.illegal_actions == 1
    assert result.legal_actions == 0
    assert result.steps[0].agent_result.parsed_action == "move_east"
    assert result.steps[0].action_taken is None
    assert agent.recent_actions == []


def test_runtime_metadata_records_actual_settings_and_seed_schedule():
    metadata = runtime_metadata(None, model_seed=123, episode_seeds=[123, 124])
    generation = metadata["generation"]

    assert generation["version"] == GENERATION_VERSION
    for key, value in LOCAL_GENERATION_SETTINGS.items():
        assert generation[key] == value
    assert generation["base_seed"] == 123
    assert generation["episode_seeds"] == [123, 124]
