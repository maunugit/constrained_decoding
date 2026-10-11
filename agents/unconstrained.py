"""Unconstrained agent — parses raw text into the puzzle-wide action language."""

import outlines
from llama_cpp import Llama

from agents.base import Agent, AgentResult
from config import LOCAL_GENERATION_SETTINGS


PROMPT_VERSION = "puzzle_agent_v1"
PARSER_VERSION = "fuzzy_action_parser_v2_global_action_space"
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


def parse_action_with_method(
    raw_output: str,
    action_space: list[str],
) -> tuple[str | None, str | None]:
    """Extract a canonical puzzle action and report the matching method.

    ``action_space`` is the puzzle-wide action language, not the actions valid
    in the current state. Legality is evaluated separately after parsing.

    Matching strategy (in order):
    1. Exact match
    2. Case-insensitive match
    3. Normalized match (strip filler words like "the", "a", "I'll")
    4. Substring match — longest canonical action found in output wins
       (longest-first prevents "take gem" matching before "take gem on pedestal")
    Returns ``(None, None)`` if no match is found.
    """
    stripped = raw_output.strip()

    # 1. Exact match
    if stripped in action_space:
        return stripped, "exact"

    # 2. Case-insensitive match
    lower = stripped.lower()
    for action in action_space:
        if action.lower() == lower:
            return action, "case_insensitive"

    # 3. Normalized match (handles "take the key" -> "take key")
    normalized = _normalize(stripped)
    for action in action_space:
        if _normalize(action) == normalized:
            return action, "normalized"

    # 4. Substring match — longest valid action first to avoid partial matches
    #    (e.g., "take gem" shouldn't match when "take gem on pedestal" is also valid)
    sorted_actions = sorted(action_space, key=len, reverse=True)
    for action in sorted_actions:
        if action in lower:
            return action, "substring"

    return None, None


def parse_action(raw_output: str, action_space: list[str]) -> str | None:
    """Return the canonical action parsed from the puzzle-wide action space."""
    parsed, _method = parse_action_with_method(raw_output, action_space)
    return parsed


class UnconstrainedAgent(Agent):
    """Agent that generates text without decoding constraints.

    The model receives the observation and valid actions in the prompt,
    but nothing prevents it from outputting invalid text.
    """

    # Class-level default so instances built without __init__ keep Experiment 1 behaviour.
    prompt_variant = "exp1"

    def __init__(self, llm: Llama, prompt_variant: str = "exp1"):
        self.llm = llm
        self.model = outlines.from_llamacpp(llm)
        self.generator = outlines.Generator(self.model)
        self.prompt_variant = prompt_variant
        self.recent_actions: list[str] = []

    def act(
        self,
        observation: str,
        valid_actions: list[str],
        action_space: list[str] | None = None,
    ) -> AgentResult:
        # Local import: agents.prompting reuses PROMPT_TEMPLATE from this module.
        from agents.prompting import build_prompt

        prompt = build_prompt(
            self.prompt_variant,
            observation,
            valid_actions,
            action_space,
            self.recent_actions[-HISTORY_WINDOW:],
        )

        raw_output = self.generator(prompt, **LOCAL_GENERATION_SETTINGS)
        parse_candidates = action_space if action_space is not None else valid_actions
        parsed, parse_method = parse_action_with_method(raw_output, parse_candidates)
        was_legal = parsed in valid_actions if parsed is not None else False

        if was_legal:
            self.recent_actions.append(parsed)

        return AgentResult(
            raw_output=raw_output,
            parsed_action=parsed,
            was_legal=was_legal,
            parse_method=parse_method,
            was_exact=parse_method == "exact",
        )

    def reset(self, seed: int | None = None) -> None:
        self.recent_actions = []
        if seed is not None:
            self.llm.set_seed(seed)
