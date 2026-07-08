"""Abstract base class for agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class AgentResult:
    """Result of an agent's action attempt."""
    raw_output: str        # exact text the model produced
    parsed_action: str | None  # matched action, or None if parse failed
    was_legal: bool        # whether parsed_action is in valid_actions


class Agent(ABC):
    """Abstract agent interface. Both constrained and unconstrained agents implement this."""

    @abstractmethod
    def act(self, observation: str, valid_actions: list[str]) -> AgentResult:
        """Choose an action given an observation and list of valid actions.

        Parameters
        ----------
        observation
            Textual description of the current game state.
        valid_actions
            List of currently valid action strings.

        Returns
        -------
        AgentResult
            Contains raw output, parsed action, and legality flag.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal state between episodes."""
        ...
