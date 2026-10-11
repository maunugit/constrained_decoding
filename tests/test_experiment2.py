"""Tests for the Experiment 2 additions (prompt variants, action grammar, feedback).

The key guarantee: with default settings, Experiment 1 behaviour is unchanged.
"""

import re

import pytest

from agents.base import Agent, AgentResult
from agents.game_loop import FEEDBACK_ILLEGAL, FEEDBACK_PARSE_FAILURE, run_episode
from agents.prompting import PROMPT_VARIANTS, build_prompt, prompt_variant_metadata
from agents.unconstrained import PROMPT_TEMPLATE, format_history
from environment.action_language import (
    action_separator,
    action_templates,
    describe_action_language,
)
from run_experiment import PUZZLE_REGISTRY, resolve_puzzle_selection


ALL_PUZZLES = [cls() for cls in PUZZLE_REGISTRY.values()]


# --- Prompts -----------------------------------------------------------------

@pytest.mark.parametrize("history", [[], ["look"], ["take_key", "move_north", "look", "move_south", "look"]])
def test_exp1_prompt_is_the_experiment1_template(history):
    puzzle = PUZZLE_REGISTRY["easy_linear_flat"]()
    state = puzzle.create_initial_state()
    obs, valid = puzzle.get_observation(state), puzzle.get_valid_actions(state)
    expected = PROMPT_TEMPLATE.format(
        observation=obs, history_section=format_history(history), valid_actions=", ".join(valid)
    )
    assert build_prompt("exp1", obs, valid, puzzle.get_action_space(), history) == expected


def test_l0_without_feedback_is_byte_identical_to_exp1():
    for puzzle in ALL_PUZZLES:
        state = puzzle.create_initial_state()
        args = (puzzle.get_observation(state), puzzle.get_valid_actions(state), puzzle.get_action_space(), ["look"])
        assert build_prompt("L0", *args) == build_prompt("exp1", *args)


def test_l2_prompt_hides_valid_actions():
    puzzle = PUZZLE_REGISTRY["moderate_legality_flat"]()
    state = puzzle.create_initial_state()
    prompt = build_prompt("L2", puzzle.get_observation(state), puzzle.get_valid_actions(state),
                          puzzle.get_action_space(), [])
    assert "Valid actions:" not in prompt
    assert "Action format:" in prompt
    assert "use_crowbar_on_cabinet" not in prompt


def test_l1_lists_the_canonical_space_not_the_valid_set():
    puzzle = PUZZLE_REGISTRY["moderate_legality_flat"]()
    state = puzzle.create_initial_state()
    prompt = build_prompt("L1", puzzle.get_observation(state), puzzle.get_valid_actions(state),
                          puzzle.get_action_space(), [])
    assert "Valid actions:" not in prompt
    assert ", ".join(puzzle.get_action_space()) in prompt  # = Canonical Choice's admitted set
    assert "use_crowbar_on_cabinet" in prompt  # exists in the puzzle, not valid at the start


def test_l2_instruction_does_not_point_to_observation_wording():
    for puzzle in ALL_PUZZLES:
        assert "observation" not in describe_action_language(puzzle.get_action_space())


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        build_prompt("L9", "obs", ["look"], ["look"], [])
    with pytest.raises(ValueError):
        prompt_variant_metadata("L9")


def test_variant_metadata_versions_are_distinct():
    versions = {prompt_variant_metadata(v)["prompt_version"] for v in PROMPT_VARIANTS}
    assert len(versions) == len(PROMPT_VARIANTS)


# --- Action grammar ------------------------------------------------------------

@pytest.mark.parametrize("puzzle", ALL_PUZZLES, ids=lambda p: p.name)
def test_grammar_leaks_no_object_names(puzzle):
    description = describe_action_language(puzzle.get_action_space())
    placeholders = {"<direction>", "<object>", "<target>"}
    for template in action_templates(puzzle.get_action_space()):
        words = set(re.split(r"[_ ]", template)) - placeholders - {"on"}
        assert len(words) == 1, template  # only the verb is concrete
    for action in puzzle.get_action_space():
        if action != "look":
            assert action not in description


@pytest.mark.parametrize("puzzle", ALL_PUZZLES, ids=lambda p: p.name)
def test_grammar_separator_matches_rendering(puzzle):
    style = action_separator(puzzle.get_action_space())
    assert style == ("flat" if puzzle.name.endswith("_flat") else "param")
    for template in action_templates(puzzle.get_action_space()):
        if template != "look":
            assert ("_" in template) == (style == "flat")


def test_grammar_covers_every_canonical_action():
    """Each canonical action instantiates one of the listed templates."""
    for puzzle in ALL_PUZZLES:
        templates = action_templates(puzzle.get_action_space())
        for action in puzzle.get_action_space():
            verb = re.split(r"[_ ]", action)[0]
            assert any(t.split("_")[0].split(" ")[0] == verb for t in templates), action


# --- Environment feedback ------------------------------------------------------

class ScriptedAgent(Agent):
    """Plays a fixed list of outputs and records the observations it was shown."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.seen = []

    def act(self, observation, valid_actions, action_space=None):
        self.seen.append(observation)
        raw = self.outputs.pop(0)
        parsed = raw if raw in (action_space or []) else None
        return AgentResult(raw_output=raw, parsed_action=parsed, was_legal=parsed in valid_actions)

    def reset(self, seed=None):
        pass


def test_feedback_after_failures_only():
    puzzle = PUZZLE_REGISTRY["easy_linear_flat"]()
    # gibberish (parse failure), open_chest (illegal at start), take_key (legal), look (legal)
    agent = ScriptedAgent(["please help", "open_chest", "take_key", "look"])
    result = run_episode(agent, puzzle, max_steps=4, env_feedback=True)

    first_obs = puzzle.get_observation(puzzle.create_initial_state())
    assert agent.seen[0] == first_obs
    assert agent.seen[1] == f"{first_obs}\n{FEEDBACK_PARSE_FAILURE}"
    assert agent.seen[2] == f"{first_obs}\n{FEEDBACK_ILLEGAL.format(action='open_chest')}"
    assert FEEDBACK_ILLEGAL.split('"')[0] not in agent.seen[3]  # after a legal action: no feedback

    logged = [s.to_dict()["environment_feedback"] for s in result.steps]
    assert logged == ["", FEEDBACK_PARSE_FAILURE, FEEDBACK_ILLEGAL.format(action="open_chest"), ""]
    # The logged observation is always the raw environment text.
    assert all("Your last" not in s.observation for s in result.steps)


def test_feedback_disabled_by_default_and_not_logged():
    puzzle = PUZZLE_REGISTRY["easy_linear_flat"]()
    agent = ScriptedAgent(["please help", "open_chest", "take_key"])
    result = run_episode(agent, puzzle, max_steps=3)
    first_obs = puzzle.get_observation(puzzle.create_initial_state())
    assert agent.seen[:2] == [first_obs, first_obs]
    assert all("environment_feedback" not in s.to_dict() for s in result.steps)


# --- Runner ----------------------------------------------------------------------

def test_all_flat_selection():
    names = [p.name for p in resolve_puzzle_selection("all_flat")]
    assert names == [n for n in PUZZLE_REGISTRY if n.endswith("_flat")]
    assert len(names) == 5
