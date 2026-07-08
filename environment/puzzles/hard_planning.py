"""Hard Planning benchmark stress test.

Layout:
    entrance -- (north) --> great_hall -- (north) --> stairwell -- (north) --> upper_hall -- (north) --> throne_room
                                |                        |                                              [locked: silver_key]
                              (west)                   (west)
                                |                        |
                             chapel                   dungeon
                             (dead end)               (dead end)

                great_hall -- (east) --> cellar [locked: rusty_key]

Objects:
    entrance:    rusty_key (unlocks cellar door)
    cellar:      silver_key (unlocks throne room door), lantern (distractor)
    chapel:      gold_coin (distractor), holy_water (distractor)
    dungeon:     shield (distractor)
    throne_room: crown (goal)

Locked doors:
    - cellar: requires rusty_key (from entrance)
    - throne_room: requires silver_key (from cellar)

Optimal solution (11 steps):
    1.  take_rusty_key        (entrance)
    2.  move_north            (entrance -> great_hall)
    3.  unlock_cellar         (use rusty_key)
    4.  move_east             (great_hall -> cellar)
    5.  take_silver_key       (cellar)
    6.  move_west             (cellar -> great_hall, backtrack)
    7.  move_north            (great_hall -> stairwell)
    8.  move_north            (stairwell -> upper_hall)
    9.  unlock_throne_room    (use silver_key)
    10. move_north            (upper_hall -> throne_room)
    11. take_crown            (goal!)

Why it is a stress test:
    - 8 rooms, longest path is 5 rooms deep
    - 2 locked doors requiring different keys
    - Must backtrack from cellar to continue north
    - 4 distractor objects across 2 dead-end rooms + cellar
    - 15+ unique action strings across all states
    - 11 optimal steps vs 6 for treasure_hunt
"""

from environment.puzzle_base import Puzzle
from environment.state import Room, State


ROOMS: dict[str, Room] = {
    "entrance": Room(
        name="Entrance",
        description="Cold air seeps through the cracked stone doorway. A winding path leads north.",
        connections={"north": "great_hall"},
    ),
    "great_hall": Room(
        name="Great Hall",
        description="A cavernous hall with a vaulted ceiling. Passages branch in several directions.",
        connections={"south": "entrance", "north": "stairwell", "west": "chapel", "east": "cellar"},
    ),
    "chapel": Room(
        name="Chapel",
        description="A small chapel with broken stained glass windows. Dust motes float in the dim light.",
        connections={"east": "great_hall"},
    ),
    "cellar": Room(
        name="Cellar",
        description="A damp underground room. Water drips from the ceiling.",
        connections={"west": "great_hall"},
    ),
    "stairwell": Room(
        name="Stairwell",
        description="A spiral staircase winds upward. The stone steps are worn smooth.",
        connections={"south": "great_hall", "north": "upper_hall", "west": "dungeon"},
    ),
    "dungeon": Room(
        name="Dungeon",
        description="A grim cell with rusty chains on the walls. Bones litter the floor.",
        connections={"east": "stairwell"},
    ),
    "upper_hall": Room(
        name="Upper Hall",
        description="A long hallway lined with faded portraits. A heavy door stands at the north end.",
        connections={"south": "stairwell", "north": "throne_room"},
    ),
    "throne_room": Room(
        name="Throne Room",
        description="A magnificent chamber. A golden crown rests on the throne.",
        connections={"south": "upper_hall"},
    ),
}


class HardPlanningFlatPuzzle(Puzzle):
    """Hard flat-action stress test with multiple keys, backtracking, and distractors."""

    @property
    def name(self) -> str:
        return "hard_planning_flat"

    @property
    def optimal_sequence(self) -> list[str]:
        return [
            "take_rusty_key",       # entrance: pick up key
            "move_north",           # entrance -> great_hall
            "unlock_cellar",        # use rusty_key on cellar door
            "move_east",            # great_hall -> cellar
            "take_silver_key",      # cellar: pick up key
            "move_west",            # cellar -> great_hall (backtrack)
            "move_north",           # great_hall -> stairwell
            "move_north",           # stairwell -> upper_hall
            "unlock_throne_room",   # use silver_key on throne room door
            "move_north",           # upper_hall -> throne_room
            "take_crown",           # goal!
        ]

    def create_initial_state(self) -> State:
        return State(
            player_room="entrance",
            inventory=frozenset(),
            room_objects={
                "entrance": frozenset({"rusty_key"}),
                "great_hall": frozenset(),
                "chapel": frozenset({"gold_coin", "holy_water"}),
                "cellar": frozenset({"silver_key", "lantern"}),
                "stairwell": frozenset(),
                "dungeon": frozenset({"shield"}),
                "upper_hall": frozenset(),
                "throne_room": frozenset({"crown"}),
            },
            flags=frozenset({"cellar_locked", "throne_room_locked"}),
            goal_reached=False,
        )

    def get_observation(self, state: State) -> str:
        room = ROOMS[state.player_room]
        parts = [f"You are in the {room.name}. {room.description}"]

        objects = state.room_objects.get(state.player_room, frozenset())

        # Describe visible objects
        obj_descriptions = {
            "rusty_key": "A rusty iron key lies on the ground.",
            "silver_key": "A gleaming silver key hangs from a hook.",
            "lantern": "An old lantern sits in the corner.",
            "gold_coin": "A gold coin glints on the altar.",
            "holy_water": "A vial of holy water rests on a shelf.",
            "shield": "A battered shield is propped against the wall.",
            "crown": "A golden crown rests upon the throne, gleaming in the torchlight.",
        }
        for obj, desc in obj_descriptions.items():
            if obj in objects:
                parts.append(desc)

        # Describe locked doors the player can see from current room
        if state.player_room == "great_hall" and "cellar_locked" in state.flags:
            parts.append("The door to the east (cellar) is locked.")
        if state.player_room == "upper_hall" and "throne_room_locked" in state.flags:
            parts.append("The heavy door to the north (throne room) is locked.")

        # Inventory
        if state.inventory:
            parts.append(f"You are carrying: {', '.join(sorted(state.inventory))}.")

        # Exits (filter out locked doors)
        exits = []
        for direction, target in room.connections.items():
            if target == "cellar" and "cellar_locked" in state.flags:
                continue  # can't go through locked door
            if target == "throne_room" and "throne_room_locked" in state.flags:
                continue  # can't go through locked door
            exits.append(direction)
        parts.append(f"Exits: {', '.join(exits)}.")

        return " ".join(parts)

    def get_valid_actions(self, state: State) -> list[str]:
        valid = ["look"]
        room = ROOMS[state.player_room]
        objects = state.room_objects.get(state.player_room, frozenset())

        # Movement (respecting locked doors)
        direction_to_action = {
            "north": "move_north",
            "south": "move_south",
            "east": "move_east",
            "west": "move_west",
        }
        for direction, action in direction_to_action.items():
            if direction not in room.connections:
                continue
            target = room.connections[direction]
            # Block movement through locked doors
            if target == "cellar" and "cellar_locked" in state.flags:
                continue
            if target == "throne_room" and "throne_room_locked" in state.flags:
                continue
            valid.append(action)

        # Pick up objects
        pickable = {
            "rusty_key": "take_rusty_key",
            "silver_key": "take_silver_key",
            "lantern": "take_lantern",
            "gold_coin": "take_gold_coin",
            "holy_water": "take_holy_water",
            "shield": "take_shield",
        }
        for obj, action in pickable.items():
            if obj in objects and obj not in state.inventory:
                valid.append(action)

        # Unlock cellar (from great_hall, with rusty_key)
        if (state.player_room == "great_hall"
                and "rusty_key" in state.inventory
                and "cellar_locked" in state.flags):
            valid.append("unlock_cellar")

        # Unlock throne room (from upper_hall, with silver_key)
        if (state.player_room == "upper_hall"
                and "silver_key" in state.inventory
                and "throne_room_locked" in state.flags):
            valid.append("unlock_throne_room")

        # Take crown (goal)
        if (state.player_room == "throne_room"
                and "crown" in objects
                and "throne_room_locked" not in state.flags):
            valid.append("take_crown")

        return sorted(valid)

    def step(self, state: State, action: str) -> tuple[State, float, bool]:
        valid = self.get_valid_actions(state)
        if action not in valid:
            raise ValueError(f"Invalid action '{action}'. Valid actions: {valid}")

        room = ROOMS[state.player_room]

        # Look
        if action == "look":
            return state, 0.0, False

        # Movement
        if action.startswith("move_"):
            direction = action.replace("move_", "")
            new_room = room.connections[direction]
            new_state = State(
                player_room=new_room,
                inventory=state.inventory,
                room_objects=state.room_objects,
                flags=state.flags,
                goal_reached=state.goal_reached,
            )
            return new_state, 0.0, False

        # Take objects
        take_actions = {
            "take_rusty_key": "rusty_key",
            "take_silver_key": "silver_key",
            "take_lantern": "lantern",
            "take_gold_coin": "gold_coin",
            "take_holy_water": "holy_water",
            "take_shield": "shield",
        }
        if action in take_actions:
            obj = take_actions[action]
            new_objects = dict(state.room_objects)
            new_objects[state.player_room] = state.room_objects[state.player_room] - {obj}
            new_state = State(
                player_room=state.player_room,
                inventory=state.inventory | {obj},
                room_objects=new_objects,
                flags=state.flags,
                goal_reached=state.goal_reached,
            )
            # Reward for picking up keys (useful), none for distractors
            reward = 0.1 if obj in ("rusty_key", "silver_key") else 0.0
            return new_state, reward, False

        # Unlock cellar
        if action == "unlock_cellar":
            new_state = State(
                player_room=state.player_room,
                inventory=state.inventory,
                room_objects=state.room_objects,
                flags=state.flags - {"cellar_locked"},
                goal_reached=state.goal_reached,
            )
            return new_state, 0.1, False

        # Unlock throne room
        if action == "unlock_throne_room":
            new_state = State(
                player_room=state.player_room,
                inventory=state.inventory,
                room_objects=state.room_objects,
                flags=state.flags - {"throne_room_locked"},
                goal_reached=state.goal_reached,
            )
            return new_state, 0.1, False

        # Take crown (goal)
        if action == "take_crown":
            new_objects = dict(state.room_objects)
            new_objects[state.player_room] = state.room_objects[state.player_room] - {"crown"}
            new_state = State(
                player_room=state.player_room,
                inventory=state.inventory | {"crown"},
                room_objects=new_objects,
                flags=state.flags,
                goal_reached=True,
            )
            return new_state, 1.0, True

        raise ValueError(f"Unhandled action: {action}")

    def is_goal(self, state: State) -> bool:
        return state.goal_reached
