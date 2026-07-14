"""Tests for exactness, parseability, legality, and application taxonomy."""

from agents.base import Agent, AgentResult
from agents.game_loop import run_episode
from agents.unconstrained import parse_action_with_method
from analyze import primary_metrics
from environment.puzzles.easy_linear import EasyLinearFlatPuzzle, EasyLinearParamPuzzle


class ScriptedParsingAgent(Agent):
    def __init__(self, raw_output: str):
        self.raw_output = raw_output

    def act(self, observation, valid_actions, action_space=None):
        del observation
        candidates = action_space if action_space is not None else valid_actions
        parsed, method = parse_action_with_method(self.raw_output, candidates)
        return AgentResult(
            raw_output=self.raw_output,
            parsed_action=parsed,
            was_legal=parsed in valid_actions if parsed is not None else False,
            parse_method=method,
            was_exact=method == "exact",
        )

    def reset(self, seed=None):
        del seed


def test_exact_recognized_but_illegal_action_is_not_a_parse_failure():
    result = run_episode(
        ScriptedParsingAgent("move_east"),
        EasyLinearFlatPuzzle(),
        max_steps=1,
    )

    assert result.exact_action_outputs == 1
    assert result.parseable_actions == 1
    assert result.parser_recoveries == 0
    assert result.parse_failures == 0
    assert result.illegal_actions == 1
    assert result.legal_actions == 0
    assert result.steps[0].agent_result.parsed_action == "move_east"
    assert result.steps[0].action_taken is None
    assert result.steps[0].was_legal is False


def test_unrecognized_output_is_a_true_parse_failure():
    result = run_episode(
        ScriptedParsingAgent("fly away"),
        EasyLinearFlatPuzzle(),
        max_steps=1,
    )

    assert result.exact_action_outputs == 0
    assert result.parseable_actions == 0
    assert result.parse_failures == 1
    assert result.illegal_actions == 0
    assert result.legal_actions == 0


def test_fuzzy_parser_recovery_is_distinct_from_exact_compliance():
    result = run_episode(
        ScriptedParsingAgent("I will take the key"),
        EasyLinearParamPuzzle(),
        max_steps=1,
    )

    assert result.exact_action_outputs == 0
    assert result.parseable_actions == 1
    assert result.parser_recoveries == 1
    assert result.parse_failures == 0
    assert result.illegal_actions == 0
    assert result.legal_actions == 1
    assert result.steps[0].action_taken == "take key"


def test_historical_log_steps_are_reclassified_from_raw_output():
    condition = {
        "episodes": [
            {
                "success": False,
                "total_steps": 1,
                "parse_failures": 1,
                "illegal_actions": 0,
                "steps": [
                    {
                        "raw_output": "move_east",
                        "parsed_action": None,
                        "valid_actions": ["look", "move_north", "take_key"],
                        "action_taken": None,
                    }
                ],
            }
        ]
    }
    puzzle = EasyLinearFlatPuzzle()

    metrics = primary_metrics(condition, puzzle.get_action_space())

    assert metrics["exact_action_rate"] == 1.0
    assert metrics["parseable_action_rate"] == 1.0
    assert metrics["parse_failure_rate"] == 0.0
    assert metrics["illegal_action_rate"] == 1.0
    assert metrics["legal_action_rate"] == 0.0
