"""Constrained agents — uses Outlines constraints to guarantee valid actions.

Two active variants:
- ConstrainedAgent: uses Choice() to pick from a flat list of valid action strings.
  Mechanism: FSM-based logit masking.
  
- ConstrainedRegexAgent: uses Regex() with a flat alternation pattern (functionally
  equivalent to Choice). Mechanism: FSM-based logit masking.
"""

import outlines
from outlines.types import Choice
from outlines.types.dsl import Regex
from llama_cpp import Llama

from agents.base import Agent, AgentResult
from agents.unconstrained import HISTORY_WINDOW, PROMPT_TEMPLATE, format_history
from environment.action_format import build_regex


class ConstrainedAgent(Agent):
    """Agent that uses constrained decoding via Outlines.

    The output is guaranteed to be one of the valid actions —
    parse failures and illegal actions are impossible by construction.
    A new Choice constraint is built each turn from the current valid actions.
    """

    def __init__(self, llm: Llama):
        self.model = outlines.from_llamacpp(llm)
        self.recent_actions: list[str] = []

    def act(self, observation: str, valid_actions: list[str]) -> AgentResult:
        prompt = PROMPT_TEMPLATE.format(
            observation=observation,
            history_section=format_history(self.recent_actions[-HISTORY_WINDOW:]),
            valid_actions=", ".join(valid_actions),
        )

        # Build a new generator each turn with the current valid actions
        generator = outlines.Generator(self.model, Choice(valid_actions))
        raw_output = generator(prompt)

        self.recent_actions.append(raw_output)

        return AgentResult(
            raw_output=raw_output,
            parsed_action=raw_output,
            was_legal=True,
        )

    def reset(self) -> None:
        self.recent_actions = []


class ConstrainedRegexAgent(Agent):
    """Agent that uses Outlines Regex constraint for parameterized actions.

    Like ConstrainedAgent, the output is guaranteed to be one of the valid
    actions. The difference is the constraint mechanism: instead of Choice
    (which picks from a flat list), Regex forces the model to generate tokens
    that match a regex pattern built from the valid actions.

    With parameterized actions like "use key on chest", the model generates
    "use " first, then the constraint narrows the continuation to valid
    parameters — this is the key structural difference from Choice.
    """

    def __init__(self, llm: Llama):
        self.model = outlines.from_llamacpp(llm)
        self.recent_actions: list[str] = []

    def act(self, observation: str, valid_actions: list[str]) -> AgentResult:
        prompt = PROMPT_TEMPLATE.format(
            observation=observation,
            history_section=format_history(self.recent_actions[-HISTORY_WINDOW:]),
            valid_actions=", ".join(valid_actions),
        )

        # Build a regex pattern that matches exactly the valid actions
        pattern = build_regex(valid_actions)
        generator = outlines.Generator(self.model, Regex(pattern))
        raw_output = generator(prompt)

        self.recent_actions.append(raw_output)

        return AgentResult(
            raw_output=raw_output,
            parsed_action=raw_output,
            was_legal=True,
        )

    def reset(self) -> None:
        self.recent_actions = []
