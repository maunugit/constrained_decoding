"""Tests for parameterized action format helpers."""

import pytest

from environment.action_format import (
    build_action,
    parse_action_parts,
)


# --- build_action ---


class TestBuildAction:
    def test_verb_only(self):
        assert build_action("look") == "look"

    def test_verb_object(self):
        assert build_action("take", "key") == "take key"

    def test_verb_object_target(self):
        assert build_action("use", "scroll", "gate") == "use scroll on gate"

    def test_move_direction(self):
        assert build_action("move", "north") == "move north"

    def test_open_object(self):
        assert build_action("open", "chest") == "open chest"

    def test_target_without_object_raises(self):
        with pytest.raises(ValueError, match="Cannot have a target without an object"):
            build_action("use", target="gate")


# --- parse_action_parts ---


class TestParseActionParts:
    def test_verb_only(self):
        assert parse_action_parts("look") == ("look",)

    def test_verb_object(self):
        assert parse_action_parts("take key") == ("take", "key")

    def test_verb_object_target(self):
        assert parse_action_parts("use scroll on gate") == ("use", "scroll", "gate")

    def test_move_direction(self):
        assert parse_action_parts("move north") == ("move", "north")

    def test_invalid_three_words_no_preposition(self):
        with pytest.raises(ValueError, match="Invalid parameterized action format"):
            parse_action_parts("take big key")

    def test_invalid_five_words(self):
        with pytest.raises(ValueError, match="Invalid parameterized action format"):
            parse_action_parts("use big scroll on gate")

    def test_empty_string(self):
        with pytest.raises(ValueError):
            parse_action_parts("")


# --- roundtrip ---


class TestRoundtrip:
    """build_action and parse_action_parts should be inverses."""

    @pytest.mark.parametrize(
        "verb, obj, target",
        [
            ("look", None, None),
            ("take", "key", None),
            ("move", "north", None),
            ("use", "scroll", "gate"),
            ("open", "chest", None),
            ("unlock", "door", None),
            ("use", "lantern", "darkness"),
        ],
    )
    def test_roundtrip(self, verb, obj, target):
        action_str = build_action(verb, obj, target)
        parts = parse_action_parts(action_str)
        expected = tuple(p for p in (verb, obj, target) if p is not None)
        assert parts == expected
