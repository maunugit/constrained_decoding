"""Describe a puzzle's action language without listing concrete actions.

Experiment 2 (level L2) tells the model only the *format* of actions, e.g.
``take_<object>`` or ``use <object> on <target>``, instead of listing the
actions that exist or are currently valid. The description is derived
deterministically from the puzzle-wide canonical action space, so it contains
exactly the verb patterns the puzzle uses and no real object names.
"""

from environment.action_format import parse_action_parts

ACTION_GRAMMAR_VERSION = "action_grammar_v2"

# One generic example per separator style; "lamp" exists in no puzzle.
_EXAMPLE = {"flat": "take_lamp", "param": "take lamp"}


def action_separator(action_space: list[str]) -> str:
    """Return 'flat' (underscore-joined) or 'param' (space-joined)."""
    multiword = [a for a in action_space if a != "look"]
    if all("_" in a and " " not in a for a in multiword):
        return "flat"
    if all(" " in a and "_" not in a for a in multiword):
        return "param"
    raise ValueError("Action space mixes flat and parameterized actions")


def _template(action: str, style: str) -> str:
    if style == "param":
        parts = parse_action_parts(action)
        verb = parts[0]
        if verb == "move":
            return "move <direction>"
        if len(parts) == 3:
            return f"{verb} <object> on <target>"
        return f"{verb} <object>" if len(parts) == 2 else verb

    tokens = action.split("_")
    verb, rest = tokens[0], tokens[1:]
    if verb == "move":
        return "move_<direction>"
    if "on" in rest:
        return f"{verb}_<object>_on_<target>"
    return f"{verb}_<object>" if rest else verb


def action_templates(action_space: list[str]) -> list[str]:
    """Distinct verb patterns of the action space, ``look`` first, then sorted."""
    style = action_separator(action_space)
    templates = {_template(a, style) for a in action_space}
    return sorted(templates, key=lambda t: (t != "look", t))


def describe_action_language(action_space: list[str]) -> str:
    """One-line description used in the L2 prompt."""
    style = action_separator(action_space)
    joiner = "underscores" if style == "flat" else "spaces"
    # v2 (after pilot, 11 Oct): no "as they appear in the observation" - room text
    # uses adjectives ("small brass key") that action names omit (take_key), and
    # that instruction made the model copy them (take_brass_key).
    return (
        f"{', '.join(action_templates(action_space))}. "
        f"Write actions in lowercase with {joiner} between words "
        f"(for example: {_EXAMPLE[style]})."
    )
