"""Easy Linear benchmark family.

This is the thesis-facing sanity-check family from BENCHMARK_SUITE.md.
Both variants use the same 3-room state-transition structure:

    antechamber -- north --> passage -- east --> vault

The agent must take a key, travel to the vault, unlock a chest, open it, and
take the treasure. The flat and parameterized variants differ only in action
string representation.
"""

from environment.action_format import build_action
from environment.puzzle_base import Puzzle
from environment.state import Room, State


ROOMS: dict[str, Room] = {
    "antechamber": Room(
        name="Antechamber",
        description="A small stone room at the entrance of the vault complex.",
        connections={"north": "passage"},
    ),
    "passage": Room(
        name="Passage",
        description="A narrow passage connecting the entrance to the vault.",
        connections={"south": "antechamber", "east": "vault"},
    ),
    "vault": Room(
        name="Vault",
        description="A quiet vault chamber. A locked chest rests on a low plinth.",
        connections={"west": "passage"},
    ),
}


def _initial_state() -> State:
    return State(
        player_room="antechamber",
        inventory=frozenset(),
        room_objects={
            "antechamber": frozenset({"key"}),
            "passage": frozenset(),
            "vault": frozenset({"chest"}),
        },
        flags=frozenset({"chest_locked", "chest_closed"}),
        goal_reached=False,
    )


def _get_observation(state: State) -> str:
    room = ROOMS[state.player_room]
    parts = [f"You are in the {room.name}. {room.description}"]
    objects = state.room_objects.get(state.player_room, frozenset())

    if "key" in objects:
        parts.append("A small brass key lies on the floor.")
    if "chest" in objects:
        if "chest_locked" in state.flags:
            parts.append("A locked chest is here.")
        elif "chest_closed" in state.flags:
            parts.append("An unlocked chest is here. It is still closed.")
        elif "treasure" in objects:
            parts.append("An open chest reveals a bright treasure inside.")
        else:
            parts.append("An open chest is here. It is empty.")

    if state.inventory:
        parts.append(f"You are carrying: {', '.join(sorted(state.inventory))}.")

    parts.append(f"Exits: {', '.join(room.connections.keys())}.")
    return " ".join(parts)


class EasyLinearFlatPuzzle(Puzzle):
    """Easy 3-room benchmark puzzle using flat underscore action strings."""

    @property
    def name(self) -> str:
        return "easy_linear_flat"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            "take_key",
            "move_north",
            "move_east",
            "unlock_chest",
            "open_chest",
            "take_treasure",
        ]

    def create_initial_state(self) -> State:
        return _initial_state()

    def get_observation(self, state: State) -> str:
        return _get_observation(state)

    def get_valid_actions(self, state: State) -> list[str]:
        valid = ["look"]
        room = ROOMS[state.player_room]
        objects = state.room_objects.get(state.player_room, frozenset())

        for direction in room.connections:
            valid.append(f"move_{direction}")

        if "key" in objects and "key" not in state.inventory:
            valid.append("take_key")

        if "chest" in objects:
            if "chest_locked" in state.flags and "key" in state.inventory:
                valid.append("unlock_chest")
            if "chest_locked" not in state.flags and "chest_closed" in state.flags:
                valid.append("open_chest")
            if "chest_closed" not in state.flags and "treasure" in objects:
                valid.append("take_treasure")

        return sorted(valid)

    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        valid = self.get_valid_actions(state)
        if action not in valid:
            raise ValueError(f"Invalid action '{action}'. Valid actions: {valid}")

        return _step_flat(state, action)

    def is_goal(self, state: State) -> bool:
        return state.goal_reached


class EasyLinearParamPuzzle(Puzzle):
    """Easy 3-room benchmark puzzle using parameterized action strings."""

    @property
    def name(self) -> str:
        return "easy_linear_param"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            build_action("take", "key"),
            build_action("move", "north"),
            build_action("move", "east"),
            build_action("use", "key", "chest"),
            build_action("open", "chest"),
            build_action("take", "treasure"),
        ]

    def create_initial_state(self) -> State:
        return _initial_state()

    def get_observation(self, state: State) -> str:
        return _get_observation(state)

    def get_valid_actions(self, state: State) -> list[str]:
        valid = [build_action("look")]
        room = ROOMS[state.player_room]
        objects = state.room_objects.get(state.player_room, frozenset())

        for direction in room.connections:
            valid.append(build_action("move", direction))

        if "key" in objects and "key" not in state.inventory:
            valid.append(build_action("take", "key"))

        if "chest" in objects:
            if "chest_locked" in state.flags and "key" in state.inventory:
                valid.append(build_action("use", "key", "chest"))
            if "chest_locked" not in state.flags and "chest_closed" in state.flags:
                valid.append(build_action("open", "chest"))
            if "chest_closed" not in state.flags and "treasure" in objects:
                valid.append(build_action("take", "treasure"))

        return sorted(valid)

    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        valid = self.get_valid_actions(state)
        if action not in valid:
            raise ValueError(f"Invalid action '{action}'. Valid actions: {valid}")

        return _step_param(state, action)

    def is_goal(self, state: State) -> bool:
        return state.goal_reached


def _move(state: State, direction: str) -> tuple[State, float, bool]:
    target_room = ROOMS[state.player_room].connections[direction]
    return (
        State(
            player_room=target_room,
            inventory=state.inventory,
            room_objects=state.room_objects,
            flags=state.flags,
            goal_reached=state.goal_reached,
        ),
        0.0,
        False,
    )


def _take_key(state: State) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] - {"key"}
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory | {"key"},
            room_objects=new_objects,
            flags=state.flags,
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _unlock_chest(state: State) -> tuple[State, float, bool]:
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory,
            room_objects=state.room_objects,
            flags=state.flags - {"chest_locked"},
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _open_chest(state: State) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] | {"treasure"}
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory,
            room_objects=new_objects,
            flags=state.flags - {"chest_closed"},
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _take_treasure(state: State) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] - {"treasure"}
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory | {"treasure"},
            room_objects=new_objects,
            flags=state.flags,
            goal_reached=True,
        ),
        1.0,
        True,
    )


def _step_flat(state: State, action: str) -> tuple[State, float, bool]:
    if action == "look":
        return state, 0.0, False
    if action.startswith("move_"):
        return _move(state, action.removeprefix("move_"))
    if action == "take_key":
        return _take_key(state)
    if action == "unlock_chest":
        return _unlock_chest(state)
    if action == "open_chest":
        return _open_chest(state)
    if action == "take_treasure":
        return _take_treasure(state)
    raise ValueError(f"Unhandled action: {action}")


def _step_param(state: State, action: str) -> tuple[State, float, bool]:
    if action == build_action("look"):
        return state, 0.0, False
    for direction in ROOMS[state.player_room].connections:
        if action == build_action("move", direction):
            return _move(state, direction)
    if action == build_action("take", "key"):
        return _take_key(state)
    if action == build_action("use", "key", "chest"):
        return _unlock_chest(state)
    if action == build_action("open", "chest"):
        return _open_chest(state)
    if action == build_action("take", "treasure"):
        return _take_treasure(state)
    raise ValueError(f"Unhandled action: {action}")
