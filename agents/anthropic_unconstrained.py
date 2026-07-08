"""Anthropic API-backed unconstrained agent for curiosity/baseline runs.

This agent intentionally mirrors the local UnconstrainedAgent behavior:
Claude receives the same prompt and valid-action list, generates free text, and
the existing parser maps that text back to one valid action when possible.
"""

from typing import Any

from anthropic import Anthropic

from agents.base import Agent, AgentResult
from agents.unconstrained import HISTORY_WINDOW, PROMPT_TEMPLATE, format_history, parse_action
from config import ANTHROPIC_API_KEY, ANTHROPIC_MAX_TOKENS, ANTHROPIC_MODEL


class AnthropicUnconstrainedAgent(Agent):
    """Unconstrained action-selection agent backed by the Anthropic Messages API."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        max_tokens: int = ANTHROPIC_MAX_TOKENS,
        client: Any | None = None,
    ):
        self.model_name = model_name or ANTHROPIC_MODEL
        self.max_tokens = max_tokens
        self.client = client or Anthropic(api_key=api_key or ANTHROPIC_API_KEY)
        self.recent_actions: list[str] = []

    def act(self, observation: str, valid_actions: list[str]) -> AgentResult:
        prompt = PROMPT_TEMPLATE.format(
            observation=observation,
            history_section=format_history(self.recent_actions[-HISTORY_WINDOW:]),
            valid_actions=", ".join(valid_actions),
        )

        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_output = self._extract_text(response)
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

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Extract text from an Anthropic Messages response."""
        text_parts = []
        for block in getattr(response, "content", []):
            text = getattr(block, "text", None)
            if text:
                text_parts.append(text)
        return "".join(text_parts).strip()
