"""Parameterized action format

Defines a space-separated action format to replace flat enum strings:

  Pattern              Example
  -------------------  -------------------------
  verb                 look
  verb object          take key, move north
  verb object on target   use key on chest

All parts are lowercase, single words, no underscores. The preposition "on"
is used to separate object from target in 3-part actions.

The get_valid_actions() contract (-> list[str]) stays the same — only the
shape of the strings changes. Existing flat-enum puzzles are unaffected.
"""

import re


def build_action(
    verb: str, obj: str | None = None, target: str | None = None
) -> str:
    """Construct a canonical parameterized action string.

    >>> build_action("look")
    'look'
    >>> build_action("take", "key")
    'take key'
    >>> build_action("use", "key", "chest")
    'use key on chest'
    """
    if target is not None:
        if obj is None:
            raise ValueError("Cannot have a target without an object")
        return f"{verb} {obj} on {target}"
    if obj is not None:
        return f"{verb} {obj}"
    return verb


def parse_action_parts(action: str) -> tuple[str, ...]:
    """Split a parameterized action string into its components.

    Returns (verb,), (verb, object), or (verb, object, target).
    The "on" preposition is stripped from 3-part actions.

    >>> parse_action_parts("look")
    ('look',)
    >>> parse_action_parts("take key")
    ('take', 'key')
    >>> parse_action_parts("use key on chest")
    ('use', 'key', 'chest')
    """
    parts = action.split()
    if len(parts) == 1:
        return (parts[0],)
    if len(parts) == 2:
        return (parts[0], parts[1])
    if len(parts) == 4 and parts[2] == "on":
        return (parts[0], parts[1], parts[3])
    raise ValueError(
        f"Invalid parameterized action format: {action!r}. "
        "Expected 'verb', 'verb object', or 'verb object on target'."
    )


def build_regex(valid_actions: list[str]) -> str:
    """Build a regex that matches exactly the given parameterized action strings.

    Each action is escaped so that any regex-special characters are treated
    as literals. The resulting pattern is a single alternation group.

    >>> pattern = build_regex(["look", "take key", "use key on chest"])
    >>> import re
    >>> bool(re.fullmatch(pattern, "take key"))
    True
    >>> bool(re.fullmatch(pattern, "take sword"))
    False
    """
    if not valid_actions:
        raise ValueError("valid_actions must not be empty")
    escaped = [re.escape(a) for a in valid_actions]
    return "(" + "|".join(escaped) + ")"
