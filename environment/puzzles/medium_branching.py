"""Medium Branching benchmark family.

This family tests legal decision-making under moderate branching. The optimal
path is still short, but the start room includes a dead-end branch and several
legal distractor actions are available along the way.

Both variants use the same 5-room structure:

    garden (dead end)
      |
    foyer -- east --> library -- north --> armory -- east --> vault

The agent must find a scroll, use it to open the vault gate, open the pedestal,
and take the gem. The flat and parameterized variants differ only in action
string representation.
"""

from environment.action_format import build_action
from environment.puzzle_base import Puzzle
from environment.state import Room, State


ROOMS: dict[str, Room] = {
    "foyer": Room(
        name="Foyer",
        description="A square entry room with passages leading away from it.",
        connections={"north": "garden", "east": "library"},
    ),
    "garden": Room(
        name="Garden",
        description="An overgrown side garden. It is quiet, but there is no path onward.",
        connections={"south": "foyer"},
    ),
    "library": Room(
        name="Library",
        description="A dusty library filled with broken shelves and loose pages.",
        connections={"west": "foyer", "north": "armory"},
    ),
    "armory": Room(
        name="Armory",
        description="A small armory with empty weapon racks. A passage leads east.",
        connections={"south": "library", "east": "vault"},
    ),
    "vault": Room(
        name="Vault",
        description="A cold vault chamber sealed by an iron gate.",
        connections={"west": "armory"},
    ),
}


def _initial_state() -> State:
    return State(
        player_room="foyer",
        inventory=frozenset(),
        room_objects={
            "foyer": frozenset({"torch"}),
            "garden": frozenset({"coin"}),
            "library": frozenset({"scroll"}),
            "armory": frozenset({"sword"}),
            "vault": frozenset({"gem"}),
        },
        flags=frozenset({"gate_locked", "pedestal_closed"}),
        goal_reached=False,
    )


def _get_observation(state: State) -> str:
    room = ROOMS[state.player_room]
    parts = [f"You are in the {room.name}. {room.description}"]
    objects = state.room_objects.get(state.player_room, frozenset())

    if "torch" in objects:
        parts.append("A dusty torch hangs on the wall.")
    if "coin" in objects:
        parts.append("A dull coin lies among the weeds.")
    if "scroll" in objects:
        parts.append("An old scroll rests on a reading stand.")
    if "sword" in objects:
        parts.append("A rusty sword leans against a rack.")
    if "gem" in objects and state.player_room == "vault":
        if "gate_locked" in state.flags:
            parts.append("A bright gem is visible behind the locked iron gate.")
        elif "pedestal_closed" in state.flags:
            parts.append("The gate is open. The gem is inside a closed pedestal box.")
        else:
            parts.append("The gate and pedestal are open. The gem can be taken.")

    if state.inventory:
        parts.append(f"You are carrying: {', '.join(sorted(state.inventory))}.")

    parts.append(f"Exits: {', '.join(room.connections.keys())}.")
    return " ".join(parts)


class MediumBranchingFlatPuzzle(Puzzle):
    """Medium branching benchmark puzzle using flat underscore action strings."""

    @property
    def name(self) -> str:
        return "medium_branching_flat"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            "move_east",
            "take_scroll",
            "move_north",
            "move_east",
            "use_scroll",
            "open_pedestal",
            "take_gem",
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

        for obj_name in ("torch", "coin", "scroll", "sword"):
            if obj_name in objects and obj_name not in state.inventory:
                valid.append(f"take_{obj_name}")

        if (
            state.player_room == "vault"
            and "scroll" in state.inventory
            and "gate_locked" in state.flags
        ):
            valid.append("use_scroll")

        if (
            state.player_room == "vault"
            and "gate_locked" not in state.flags
            and "pedestal_closed" in state.flags
        ):
            valid.append("open_pedestal")

        if (
            state.player_room == "vault"
            and "pedestal_closed" not in state.flags
            and "gem" in objects
        ):
            valid.append("take_gem")

        return sorted(valid)

    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        valid = self.get_valid_actions(state)
        if action not in valid:
            raise ValueError(f"Invalid action '{action}'. Valid actions: {valid}")

        return _step_flat(state, action)

    def is_goal(self, state: State) -> bool:
        return state.goal_reached


class MediumBranchingParamPuzzle(Puzzle):
    """Medium branching benchmark puzzle using parameterized action strings."""

    @property
    def name(self) -> str:
        return "medium_branching_param"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            build_action("move", "east"),
            build_action("take", "scroll"),
            build_action("move", "north"),
            build_action("move", "east"),
            build_action("use", "scroll", "gate"),
            build_action("open", "pedestal"),
            build_action("take", "gem"),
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

        for obj_name in ("torch", "coin", "scroll", "sword"):
            if obj_name in objects and obj_name not in state.inventory:
                valid.append(build_action("take", obj_name))

        if (
            state.player_room == "vault"
            and "scroll" in state.inventory
            and "gate_locked" in state.flags
        ):
            valid.append(build_action("use", "scroll", "gate"))

        if (
            state.player_room == "vault"
            and "gate_locked" not in state.flags
            and "pedestal_closed" in state.flags
        ):
            valid.append(build_action("open", "pedestal"))

        if (
            state.player_room == "vault"
            and "pedestal_closed" not in state.flags
            and "gem" in objects
        ):
            valid.append(build_action("take", "gem"))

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


def _take_object(state: State, obj_name: str) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] - {obj_name}
    reward = 0.1 if obj_name == "scroll" else 0.0
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory | {obj_name},
            room_objects=new_objects,
            flags=state.flags,
            goal_reached=state.goal_reached,
        ),
        reward,
        False,
    )


def _use_scroll(state: State) -> tuple[State, float, bool]:
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory,
            room_objects=state.room_objects,
            flags=state.flags - {"gate_locked"},
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _open_pedestal(state: State) -> tuple[State, float, bool]:
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory,
            room_objects=state.room_objects,
            flags=state.flags - {"pedestal_closed"},
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _take_gem(state: State) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] - {"gem"}
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory | {"gem"},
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
    if action.startswith("take_"):
        obj_name = action.removeprefix("take_")
        if obj_name == "gem":
            return _take_gem(state)
        return _take_object(state, obj_name)
    if action == "use_scroll":
        return _use_scroll(state)
    if action == "open_pedestal":
        return _open_pedestal(state)
    raise ValueError(f"Unhandled action: {action}")


def _step_param(state: State, action: str) -> tuple[State, float, bool]:
    if action == build_action("look"):
        return state, 0.0, False
    for direction in ROOMS[state.player_room].connections:
        if action == build_action("move", direction):
            return _move(state, direction)
    for obj_name in ("torch", "coin", "scroll", "sword"):
        if action == build_action("take", obj_name):
            return _take_object(state, obj_name)
    if action == build_action("use", "scroll", "gate"):
        return _use_scroll(state)
    if action == build_action("open", "pedestal"):
        return _open_pedestal(state)
    if action == build_action("take", "gem"):
        return _take_gem(state)
    raise ValueError(f"Unhandled action: {action}")
