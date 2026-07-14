"""Abstract base class for agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class AgentResult:
    """Result of an agent's action attempt."""
    raw_output: str        # exact text the model produced
    parsed_action: str | None  # matched action, or None if parse failed
    was_legal: bool        # whether parsed_action is in valid_actions
    parse_method: str | None = None  # exact/case-insensitive/normalized/substring
    was_exact: bool = False  # whether raw_output exactly matched a canonical action


class Agent(ABC):
    """Abstract agent interface. Both constrained and unconstrained agents implement this."""

    @abstractmethod
    def act(
        self,
        observation: str,
        valid_actions: list[str],
        action_space: list[str] | None = None,
    ) -> AgentResult:
        """Choose an action given an observation and puzzle action space.

        Parameters
        ----------
        observation
            Textual description of the current game state.
        valid_actions
            List of currently valid action strings.
        action_space
            Every canonical action recognized by the puzzle. Unconstrained
            agents parse against this broader language so that a recognized
            but currently invalid action can be classified as illegal. The
            optional default preserves compatibility with direct callers.

        Returns
        -------
        AgentResult
            Contains raw output, parsed action, and legality flag.
        """
        ...

    @abstractmethod
    def reset(self, seed: int | None = None) -> None:
        """Reset internal state and, when supported, the episode sampler seed."""
        ...
