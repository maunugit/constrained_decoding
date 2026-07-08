"""Non-LLM baseline that samples uniformly from currently valid actions."""

import random

from agents.base import Agent, AgentResult


class RandomAgent(Agent):
    """Agent that chooses a random valid action with no language model."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, observation: str, valid_actions: list[str]) -> AgentResult:
        del observation
        action = self.rng.choice(valid_actions)
        return AgentResult(
            raw_output=action,
            parsed_action=action,
            was_legal=True,
        )

    def reset(self) -> None:
        pass
