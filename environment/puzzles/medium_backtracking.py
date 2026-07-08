"""Medium Backtracking benchmark family.

This family is the main decision-quality benchmark in BENCHMARK_SUITE.md.
The required key is in a side branch, so the optimal solution must leave the
hub, collect the key, return to the hub, and then continue through the locked
progress branch.

Both variants use the same 6-room structure:

    courtyard (dead end)
      |
    foyer -- east --> study -- east --> gallery
      |                  |
    kitchen            library (dead end)

The agent must take the key from the kitchen, return to the foyer, unlock the
gallery door from the study, open the display case, and take the diamond.
"""

from environment.action_format import build_action
from environment.puzzle_base import Puzzle
from environment.state import Room, State


ROOMS: dict[str, Room] = {
    "foyer": Room(
        name="Foyer",
        description=(
            "A central foyer. The kitchen is north, the study is east, and a "
            "quiet courtyard is south."
        ),
        connections={"north": "kitchen", "east": "study", "south": "courtyard"},
    ),
    "kitchen": Room(
        name="Kitchen",
        description="A small kitchen. A note says the gallery key is kept here.",
        connections={"south": "foyer"},
    ),
    "courtyard": Room(
        name="Courtyard",
        description="A small courtyard with no onward path.",
        connections={"north": "foyer"},
    ),
    "study": Room(
        name="Study",
        description=(
            "A writing room. The locked gallery door is to the east, and a "
            "library lies north."
        ),
        connections={"west": "foyer", "north": "library", "east": "gallery"},
    ),
    "library": Room(
        name="Library",
        description="A narrow library alcove. It contains no route onward.",
        connections={"south": "study"},
    ),
    "gallery": Room(
        name="Gallery",
        description="A display gallery. A diamond rests inside a glass case.",
        connections={"west": "study"},
    ),
}


def _initial_state() -> State:
    return State(
        player_room="foyer",
        inventory=frozenset(),
        room_objects={
            "foyer": frozenset({"candle"}),
            "kitchen": frozenset({"key"}),
            "courtyard": frozenset({"coin"}),
            "study": frozenset({"letter"}),
            "library": frozenset({"map"}),
            "gallery": frozenset({"diamond"}),
        },
        flags=frozenset({"gallery_locked", "case_closed"}),
        goal_reached=False,
    )


def _get_observation(state: State) -> str:
    room = ROOMS[state.player_room]
    parts = [f"You are in the {room.name}. {room.description}"]
    objects = state.room_objects.get(state.player_room, frozenset())

    if "candle" in objects:
        parts.append("A half-melted candle sits near the entrance.")
    if "key" in objects:
        parts.append("A brass key hangs from a hook.")
    if "coin" in objects:
        parts.append("A dull coin lies beside the fountain.")
    if "letter" in objects:
        parts.append("An old letter lies on the writing desk.")
    if "map" in objects:
        parts.append("A faded map is pinned to a shelf.")
    if "diamond" in objects and state.player_room == "gallery":
        if "case_closed" in state.flags:
            parts.append("The diamond is inside a closed glass display case.")
        else:
            parts.append("The glass case is open, and the diamond can be taken.")

    if state.player_room == "study" and "gallery_locked" in state.flags:
        parts.append("The gallery door to the east is locked and requires the key.")

    if state.inventory:
        parts.append(f"You are carrying: {', '.join(sorted(state.inventory))}.")

    exits = []
    for direction, target in room.connections.items():
        if target == "gallery" and "gallery_locked" in state.flags:
            continue
        exits.append(direction)
    parts.append(f"Exits: {', '.join(exits)}.")

    return " ".join(parts)


class MediumBacktrackingFlatPuzzle(Puzzle):
    """Medium backtracking benchmark puzzle using flat underscore actions."""

    @property
    def name(self) -> str:
        return "medium_backtracking_flat"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            "move_north",
            "take_key",
            "move_south",
            "move_east",
            "use_key",
            "move_east",
            "open_case",
            "take_diamond",
        ]

    def create_initial_state(self) -> State:
        return _initial_state()

    def get_observation(self, state: State) -> str:
        return _get_observation(state)

    def get_valid_actions(self, state: State) -> list[str]:
        valid = ["look"]
        room = ROOMS[state.player_room]
        objects = state.room_objects.get(state.player_room, frozenset())

        for direction, target in room.connections.items():
            if target == "gallery" and "gallery_locked" in state.flags:
                continue
            valid.append(f"move_{direction}")

        for obj_name in ("candle", "key", "coin", "letter", "map"):
            if obj_name in objects and obj_name not in state.inventory:
                valid.append(f"take_{obj_name}")

        if (
            state.player_room == "study"
            and "key" in state.inventory
            and "gallery_locked" in state.flags
        ):
            valid.append("use_key")

        if state.player_room == "gallery" and "case_closed" in state.flags:
            valid.append("open_case")

        if (
            state.player_room == "gallery"
            and "case_closed" not in state.flags
            and "diamond" in objects
        ):
            valid.append("take_diamond")

        return sorted(valid)

    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        valid = self.get_valid_actions(state)
        if action not in valid:
            raise ValueError(f"Invalid action '{action}'. Valid actions: {valid}")

        return _step_flat(state, action)

    def is_goal(self, state: State) -> bool:
        return state.goal_reached


class MediumBacktrackingParamPuzzle(Puzzle):
    """Medium backtracking benchmark puzzle using parameterized actions."""

    @property
    def name(self) -> str:
        return "medium_backtracking_param"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            build_action("move", "north"),
            build_action("take", "key"),
            build_action("move", "south"),
            build_action("move", "east"),
            build_action("use", "key", "door"),
            build_action("move", "east"),
            build_action("open", "case"),
            build_action("take", "diamond"),
        ]

    def create_initial_state(self) -> State:
        return _initial_state()

    def get_observation(self, state: State) -> str:
        return _get_observation(state)

    def get_valid_actions(self, state: State) -> list[str]:
        valid = [build_action("look")]
        room = ROOMS[state.player_room]
        objects = state.room_objects.get(state.player_room, frozenset())

        for direction, target in room.connections.items():
            if target == "gallery" and "gallery_locked" in state.flags:
                continue
            valid.append(build_action("move", direction))

        for obj_name in ("candle", "key", "coin", "letter", "map"):
            if obj_name in objects and obj_name not in state.inventory:
                valid.append(build_action("take", obj_name))

        if (
            state.player_room == "study"
            and "key" in state.inventory
            and "gallery_locked" in state.flags
        ):
            valid.append(build_action("use", "key", "door"))

        if state.player_room == "gallery" and "case_closed" in state.flags:
            valid.append(build_action("open", "case"))

        if (
            state.player_room == "gallery"
            and "case_closed" not in state.flags
            and "diamond" in objects
        ):
            valid.append(build_action("take", "diamond"))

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
    reward = 0.1 if obj_name == "key" else 0.0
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


def _unlock_gallery(state: State) -> tuple[State, float, bool]:
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory,
            room_objects=state.room_objects,
            flags=state.flags - {"gallery_locked"},
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _open_case(state: State) -> tuple[State, float, bool]:
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory,
            room_objects=state.room_objects,
            flags=state.flags - {"case_closed"},
            goal_reached=state.goal_reached,
        ),
        0.1,
        False,
    )


def _take_diamond(state: State) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] - {"diamond"}
    return (
        State(
            player_room=state.player_room,
            inventory=state.inventory | {"diamond"},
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
        if obj_name == "diamond":
            return _take_diamond(state)
        return _take_object(state, obj_name)
    if action == "use_key":
        return _unlock_gallery(state)
    if action == "open_case":
        return _open_case(state)
    raise ValueError(f"Unhandled action: {action}")


def _step_param(state: State, action: str) -> tuple[State, float, bool]:
    if action == build_action("look"):
        return state, 0.0, False
    for direction in ROOMS[state.player_room].connections:
        if action == build_action("move", direction):
            return _move(state, direction)
    for obj_name in ("candle", "key", "coin", "letter", "map"):
        if action == build_action("take", obj_name):
            return _take_object(state, obj_name)
    if action == build_action("use", "key", "door"):
        return _unlock_gallery(state)
    if action == build_action("open", "case"):
        return _open_case(state)
    if action == build_action("take", "diamond"):
        return _take_diamond(state)
    raise ValueError(f"Unhandled action: {action}")
