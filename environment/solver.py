"""BFS solver for puzzles.

Computes optimal policy and distance-to-goal from every reachable state.
Used by analyze.py for advanced decision quality metrics (regret, progress rate, etc.).
"""

from collections import deque

from environment.puzzle_base import Puzzle
from environment.state import State


def _state_key(state: State) -> tuple:
    """Convert a State to a canonical hashable representation.

    State contains dict[str, frozenset[str]] for room_objects which isn't
    hashable. We convert it to a sorted tuple of (room, sorted_objects) pairs.
    """
    room_objects_key = tuple(
        (room, tuple(sorted(objects)))
        for room, objects in sorted(state.room_objects.items())
    )
    return (
        state.player_room,
        tuple(sorted(state.inventory)),
        room_objects_key,
        state.chest_locked,
        state.chest_open,
        state.goal_reached,
        tuple(sorted(state.flags)),
    )


class SolverResult:
    """Result of solving a puzzle: optimal policy and distances from every reachable state."""

    def __init__(
        self,
        distance: dict[tuple, int],
        policy: dict[tuple, str],
        state_map: dict[tuple, State],
    ):
        # distance[state_key] = minimum steps to reach goal from this state
        self.distance = distance
        # policy[state_key] = optimal action to take from this state
        self.policy = policy
        # state_map[state_key] = the actual State object (for debugging)
        self.state_map = state_map

    def get_distance(self, state: State) -> int | None:
        """Get distance to goal from a state. Returns None if state is unreachable from goal."""
        return self.distance.get(_state_key(state))

    def get_optimal_action(self, state: State) -> str | None:
        """Get the optimal action from a state. Returns None for goal states."""
        return self.policy.get(_state_key(state))


def solve(puzzle: Puzzle) -> SolverResult:
    """Solve a puzzle using BFS to find optimal policy from every reachable state.

    Strategy:
    1. Forward BFS from initial state to discover all reachable states and transitions.
    2. Backward BFS from goal states to compute distance-to-goal and optimal policy.
    """
    initial = puzzle.create_initial_state() # create starting point for the puzzle

    # --- Phase 1: Forward BFS to discover all reachable states and transitions ---
    # transitions[state_key] = list of (action, next_state_key)
    transitions: dict[tuple, list[tuple[str, tuple]]] = {}
    # reverse_transitions[next_state_key] = list of (action, prev_state_key)
    reverse_transitions: dict[tuple, list[tuple[str, tuple]]] = {}
    state_map: dict[tuple, State] = {}

    queue: deque[State] = deque([initial])
    initial_key = _state_key(initial)
    state_map[initial_key] = initial
    transitions[initial_key] = []

    while queue:
        state = queue.popleft()
        key = _state_key(state)

        valid_actions = puzzle.get_valid_actions(state)
        for action in valid_actions:
            next_state, _reward, _done = puzzle.step(state, action)
            next_key = _state_key(next_state)

            transitions[key].append((action, next_key))

            if next_key not in reverse_transitions:
                reverse_transitions[next_key] = []
            reverse_transitions[next_key].append((action, key))

            if next_key not in state_map:
                state_map[next_key] = next_state
                transitions[next_key] = []
                queue.append(next_state)

    # --- Phase 2: Backward BFS from goal states ---
    distance: dict[tuple, int] = {}
    policy: dict[tuple, str] = {}

    # Find all goal states
    goal_keys = [k for k, s in state_map.items() if puzzle.is_goal(s)]
    goal_queue: deque[tuple] = deque()
    for gk in goal_keys:
        distance[gk] = 0
        goal_queue.append(gk)

    while goal_queue:
        current_key = goal_queue.popleft()
        current_dist = distance[current_key]

        # Look at all states that can reach current_key
        for action, prev_key in reverse_transitions.get(current_key, []):
            if prev_key not in distance:
                distance[prev_key] = current_dist + 1
                policy[prev_key] = action
                goal_queue.append(prev_key)

    return SolverResult(distance=distance, policy=policy, state_map=state_map)
