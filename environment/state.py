"""Game state representation for the puzzle environment."""

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    """All possible actions in the environment (flat enum, Phase 1)."""
    MOVE_NORTH = "move_north"
    MOVE_SOUTH = "move_south"
    MOVE_EAST = "move_east"
    MOVE_WEST = "move_west"
    LOOK = "look"
    TAKE_KEY = "take_key"
    TAKE_TREASURE = "take_treasure"
    UNLOCK_CHEST = "unlock_chest"
    OPEN_CHEST = "open_chest"


@dataclass(frozen=True)
class Room:
    """A room in the puzzle."""
    name: str
    description: str
    # Connections to other rooms: direction -> room_id
    connections: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class State:
    """Complete game state. Immutable — step() returns a new State.

    The chest_locked/chest_open fields are specific to the original treasure hunt puzzle.
    New puzzles should use the generic `flags` frozenset for their boolean state
    (e.g., "gate_locked", "lever_pulled").
    """
    player_room: str
    inventory: frozenset[str] = field(default_factory=frozenset)
    # Objects present in each room: room_id -> frozenset of object names
    room_objects: dict[str, frozenset[str]] = field(default_factory=dict)
    # Treasure hunt-specific fields (kept for backward compatibility)
    chest_locked: bool = True
    chest_open: bool = False
    goal_reached: bool = False
    # Generic boolean flags for new puzzles
    flags: frozenset[str] = field(default_factory=frozenset)
