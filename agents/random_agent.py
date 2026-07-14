"""Non-LLM baseline that samples uniformly from currently valid actions."""

import random

from agents.base import Agent, AgentResult


class RandomAgent(Agent):
    """Agent that chooses a random valid action with no language model."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(
        self,
        observation: str,
        valid_actions: list[str],
        action_space: list[str] | None = None,
    ) -> AgentResult:
        del observation, action_space
        action = self.rng.choice(valid_actions)
        return AgentResult(
            raw_output=action,
            parsed_action=action,
            was_legal=True,
            parse_method="exact",
            was_exact=True,
        )

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.seed(seed)
