"""Unconstrained agent — generates raw text and attempts to parse it into a valid action."""

import outlines
from llama_cpp import Llama

from agents.base import Agent, AgentResult


PROMPT_VERSION = "puzzle_agent_v1"
PARSER_VERSION = "fuzzy_action_parser_v1"
HISTORY_WINDOW = 5


PROMPT_TEMPLATE = """\
You are an agent solving a puzzle. You must find and collect treasure.
Strategy: explore new rooms, pick up items, use items to unlock things.
Avoid repeating the same action. Prioritize unexplored exits and interactions over looking.

Current observation:
{observation}

{history_section}\
Valid actions: {valid_actions}

Choose exactly one action. Respond with ONLY the action name, nothing else."""


def format_history(recent_actions: list[str]) -> str:
    """Format recent action history for the prompt."""
    if not recent_actions:
        return ""
    return f"Recent actions (avoid repeating): {', '.join(recent_actions)}\n\n"


def _normalize(text: str) -> str:
    """Normalize text for fuzzy matching: lowercase, strip filler words."""
    text = text.lower().strip()
    # Remove common filler words the model might insert
    for filler in ("the ", "a ", "an ", "i'll ", "i will ", "let me ", "let's "):
        text = text.replace(filler, "")
    return text.strip()


def parse_action(raw_output: str, valid_actions: list[str]) -> str | None:
    """Try to extract a valid action from raw model output.

    Matching strategy (in order):
    1. Exact match
    2. Case-insensitive match
    3. Normalized match (strip filler words like "the", "a", "I'll")
    4. Substring match — longest valid action found in output wins
       (longest-first prevents "take gem" matching before "take gem on pedestal")
    Returns None if no match is found.
    """
    stripped = raw_output.strip()

    # 1. Exact match
    if stripped in valid_actions:
        return stripped

    # 2. Case-insensitive match
    lower = stripped.lower()
    for action in valid_actions:
        if action.lower() == lower:
            return action

    # 3. Normalized match (handles "take the key" -> "take key")
    normalized = _normalize(stripped)
    for action in valid_actions:
        if _normalize(action) == normalized:
            return action

    # 4. Substring match — longest valid action first to avoid partial matches
    #    (e.g., "take gem" shouldn't match when "take gem on pedestal" is also valid)
    sorted_actions = sorted(valid_actions, key=len, reverse=True)
    for action in sorted_actions:
        if action in lower:
            return action

    return None


class UnconstrainedAgent(Agent):
    """Agent that generates text without decoding constraints.

    The model receives the observation and valid actions in the prompt,
    but nothing prevents it from outputting invalid text.
    """

    def __init__(self, llm: Llama):
        self.model = outlines.from_llamacpp(llm)
        self.generator = outlines.Generator(self.model)
        self.recent_actions: list[str] = []

    def act(self, observation: str, valid_actions: list[str]) -> AgentResult:
        prompt = PROMPT_TEMPLATE.format(
            observation=observation,
            history_section=format_history(self.recent_actions[-HISTORY_WINDOW:]),
            valid_actions=", ".join(valid_actions),
        )

        raw_output = self.generator(prompt)
        parsed = parse_action(raw_output, valid_actions)

        if parsed is not None:
            self.recent_actions.append(parsed)

        return AgentResult(
            raw_output=raw_output,
            parsed_action=parsed,
            was_legal=parsed is not None,
        )

    def reset(self) -> None:
        self.recent_actions = []
