"""Moderate Legality benchmark family.

This family creates sustained legality pressure around a familiar key-and-
treasure objective. The locked chest is visible in the starting foyer, but the
agent must first retrieve a crowbar, use it to open a cabinet containing the
key, return to the foyer, unlock and open the chest, and take the treasure.

The flat and parameterized variants share the same rooms, state transitions,
dependencies, observations, and rewards. They differ only in action-string
rendering.

Room structure:

                 study (cabinet and key)
                   |
    workshop -- foyer (chest)
                   |
                 garden (dead end)
"""

from dataclasses import replace

from environment.action_format import build_action
from environment.puzzle_base import Puzzle
from environment.state import Room, State


ROOMS: dict[str, Room] = {
    "foyer": Room(
        name="Foyer",
        description=(
            "A central foyer containing a treasure chest. Passages lead to a "
            "study, a workshop, and a garden."
        ),
        connections={"north": "study", "east": "workshop", "south": "garden"},
    ),
    "study": Room(
        name="Study",
        description="A quiet study containing a cabinet with a stiff latch.",
        connections={"south": "foyer"},
    ),
    "workshop": Room(
        name="Workshop",
        description="A small workshop with tools arranged on a bench.",
        connections={"west": "foyer"},
    ),
    "garden": Room(
        name="Garden",
        description="A small enclosed garden with no path onward.",
        connections={"north": "foyer"},
    ),
}

DISTRACTOR_OBJECTS = ("candle", "hammer", "book", "coin")


def _initial_state() -> State:
    return State(
        player_room="foyer",
        inventory=frozenset(),
        room_objects={
            "foyer": frozenset({"candle", "treasure"}),
            "study": frozenset({"book", "key"}),
            "workshop": frozenset({"crowbar", "hammer"}),
            "garden": frozenset({"coin"}),
        },
        flags=frozenset({"cabinet_closed", "chest_locked", "chest_closed"}),
        goal_reached=False,
    )


def _get_observation(state: State) -> str:
    room = ROOMS[state.player_room]
    objects = state.room_objects.get(state.player_room, frozenset())
    parts = [f"You are in the {room.name}. {room.description}"]

    if state.player_room == "foyer":
        if "chest_locked" in state.flags:
            parts.append("The treasure chest is locked and requires a key.")
        elif "chest_closed" in state.flags:
            parts.append("The treasure chest is unlocked but still closed.")
        elif "treasure" in objects:
            parts.append("The treasure chest is open. The treasure can be taken.")

    if state.player_room == "study":
        if "cabinet_closed" in state.flags:
            parts.append(
                "The cabinet is closed. Its stiff latch could be forced with a suitable tool."
            )
        elif "key" in objects:
            parts.append("The cabinet is open, revealing a key inside.")
        else:
            parts.append("The cabinet is open and empty.")

    if "crowbar" in objects:
        parts.append("A crowbar rests on the workbench.")
    if "candle" in objects:
        parts.append("An old candle sits beside the chest.")
    if "hammer" in objects:
        parts.append("A small hammer lies beside the other tools.")
    if "book" in objects:
        parts.append("An unrelated book lies on the desk.")
    if "coin" in objects:
        parts.append("A dull coin lies in the grass.")

    if state.inventory:
        parts.append(f"You are carrying: {', '.join(sorted(state.inventory))}.")

    parts.append(f"Exits: {', '.join(room.connections.keys())}.")
    return " ".join(parts)


def _move(state: State, direction: str) -> tuple[State, float, bool]:
    target = ROOMS[state.player_room].connections[direction]
    return replace(state, player_room=target), 0.0, False


def _take(state: State, obj_name: str) -> tuple[State, float, bool]:
    new_objects = dict(state.room_objects)
    new_objects[state.player_room] = state.room_objects[state.player_room] - {obj_name}
    done = obj_name == "treasure"
    reward = 1.0 if done else (0.1 if obj_name in {"crowbar", "key"} else 0.0)
    return (
        replace(
            state,
            inventory=state.inventory | {obj_name},
            room_objects=new_objects,
            goal_reached=done,
        ),
        reward,
        done,
    )


def _remove_flag(state: State, flag: str) -> tuple[State, float, bool]:
    return replace(state, flags=state.flags - {flag}), 0.1, False


class _ModerateLegalityPuzzle(Puzzle):
    """Shared transition system; subclasses define only action rendering."""

    parameterized: bool

    def _action(
        self,
        verb: str,
        obj: str | None = None,
        target: str | None = None,
    ) -> str:
        if self.parameterized:
            return build_action(verb, obj, target)
        parts = [part for part in (verb, obj, "on" if target else None, target) if part]
        return "_".join(parts)

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            self._action("move", "east"),
            self._action("take", "crowbar"),
            self._action("move", "west"),
            self._action("move", "north"),
            self._action("use", "crowbar", "cabinet"),
            self._action("take", "key"),
            self._action("move", "south"),
            self._action("use", "key", "chest"),
            self._action("open", "chest"),
            self._action("take", "treasure"),
        ]

    def create_initial_state(self) -> State:
        return _initial_state()

    def get_observation(self, state: State) -> str:
        return _get_observation(state)

    def get_valid_actions(self, state: State) -> list[str]:
        valid = [self._action("look")]
        room = ROOMS[state.player_room]
        objects = state.room_objects.get(state.player_room, frozenset())

        valid.extend(self._action("move", direction) for direction in room.connections)

        for obj_name in DISTRACTOR_OBJECTS:
            if obj_name in objects:
                valid.append(self._action("take", obj_name))

        if "crowbar" in objects:
            valid.append(self._action("take", "crowbar"))

        if (
            state.player_room == "study"
            and "crowbar" in state.inventory
            and "cabinet_closed" in state.flags
        ):
            valid.append(self._action("use", "crowbar", "cabinet"))

        if (
            state.player_room == "study"
            and "cabinet_closed" not in state.flags
            and "key" in objects
        ):
            valid.append(self._action("take", "key"))

        if (
            state.player_room == "foyer"
            and "key" in state.inventory
            and "chest_locked" in state.flags
        ):
            valid.append(self._action("use", "key", "chest"))

        if (
            state.player_room == "foyer"
            and "chest_locked" not in state.flags
            and "chest_closed" in state.flags
        ):
            valid.append(self._action("open", "chest"))

        if (
            state.player_room == "foyer"
            and "chest_closed" not in state.flags
            and "treasure" in objects
        ):
            valid.append(self._action("take", "treasure"))

        return sorted(valid)

    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        valid = self.get_valid_actions(state)
        if action not in valid:
            raise ValueError(f"Invalid action '{action}'. Valid actions: {valid}")

        if action == self._action("look"):
            return state, 0.0, False

        for direction in ROOMS[state.player_room].connections:
            if action == self._action("move", direction):
                return _move(state, direction)

        for obj_name in (*DISTRACTOR_OBJECTS, "crowbar", "key", "treasure"):
            if action == self._action("take", obj_name):
                return _take(state, obj_name)

        if action == self._action("use", "crowbar", "cabinet"):
            return _remove_flag(state, "cabinet_closed")
        if action == self._action("use", "key", "chest"):
            return _remove_flag(state, "chest_locked")
        if action == self._action("open", "chest"):
            return _remove_flag(state, "chest_closed")

        raise ValueError(f"Unhandled action: {action}")

    def is_goal(self, state: State) -> bool:
        return state.goal_reached


class ModerateLegalityFlatPuzzle(_ModerateLegalityPuzzle):
    """Legality-pressure puzzle using flat underscore action strings."""

    parameterized = False

    @property
    def name(self) -> str:
        return "moderate_legality_flat"


class ModerateLegalityParamPuzzle(_ModerateLegalityPuzzle):
    """Legality-pressure puzzle using parameterized action strings."""

    parameterized = True

    @property
    def name(self) -> str:
        return "moderate_legality_param"
