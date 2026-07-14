"""Base class for all puzzles."""

from abc import ABC, abstractmethod

from environment.state import State


class Puzzle(ABC):
    """Abstract base class that all puzzles must implement.

    The game loop and experiment runner work with this interface,
    so any puzzle can be plugged in without changing agent or runner code.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this puzzle (e.g., 'easy_linear_flat')."""
        ...

    @property
    @abstractmethod
    def optimal_sequence(self) -> list[str]:
        """The shortest sequence of actions that solves the puzzle."""
        ...

    @abstractmethod
    def create_initial_state(self) -> State:
        """Create the starting state for this puzzle."""
        ...

    @abstractmethod
    def get_observation(self, state: State) -> str:
        """Generate a textual description of the current state."""
        ...

    @abstractmethod
    def get_valid_actions(self, state: State) -> list[str]:
        """Return the list of currently valid actions given the state."""
        ...

    def get_action_space(self) -> list[str]:
        """Return every canonical action recognized by this puzzle.

        This is deliberately broader than :meth:`get_valid_actions`: an action
        can belong to the puzzle language while being illegal in the current
        state.  The default implementation discovers the union of valid
        actions across all reachable states and caches it on the puzzle
        instance.  Puzzle implementations can override this method if they
        have a cheaper explicit action-space definition.
        """
        cached = getattr(self, "_action_space_cache", None)
        if cached is None:
            # Local import avoids a module-level Puzzle <-> solver cycle.
            from environment.solver import solve

            solver = solve(self)
            cached = tuple(sorted({
                action
                for state in solver.state_map.values()
                for action in self.get_valid_actions(state)
            }))
            self._action_space_cache = cached
        return list(cached)

    @abstractmethod
    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        """Apply an action. Returns (new_state, reward, done)."""
        ...

    @abstractmethod
    def is_goal(self, state: State) -> bool:
        """Check if the goal condition is met."""
        ...
