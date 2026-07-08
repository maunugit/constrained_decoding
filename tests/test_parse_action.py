"""Tests for the unconstrained agent's parse_action function."""

import pytest

from agents.unconstrained import parse_action


# --- Flat enum actions (existing behavior) ---


class TestFlatEnumActions:
    """Verify parse_action still works with flat enum action strings."""

    def test_exact_match(self):
        assert parse_action("move_north", ["move_north", "look"]) == "move_north"

    def test_case_insensitive(self):
        assert parse_action("MOVE_NORTH", ["move_north", "look"]) == "move_north"

    def test_substring_match(self):
        assert parse_action("I choose move_north", ["move_north", "look"]) == "move_north"

    def test_no_match(self):
        assert parse_action("fly away", ["move_north", "look"]) is None

    def test_whitespace_stripped(self):
        assert parse_action("  move_north  ", ["move_north", "look"]) == "move_north"


# --- Parameterized actions ---


class TestParameterizedActions:
    """Test parse_action with parameterized action strings."""

    def test_exact_match(self):
        actions = ["look", "take key", "move north"]
        assert parse_action("take key", actions) == "take key"

    def test_case_insensitive(self):
        actions = ["look", "take key", "move north"]
        assert parse_action("Take Key", actions) == "take key"

    def test_verb_object_target_exact(self):
        actions = ["look", "use scroll on gate"]
        assert parse_action("use scroll on gate", actions) == "use scroll on gate"


class TestFuzzyMatching:
    """Test that filler words are stripped for matching."""

    def test_filler_the(self):
        actions = ["take key", "look"]
        assert parse_action("take the key", actions) == "take key"

    def test_filler_a(self):
        actions = ["take scroll", "look"]
        assert parse_action("take a scroll", actions) == "take scroll"

    def test_filler_ill(self):
        actions = ["move north", "look"]
        assert parse_action("I'll move north", actions) == "move north"

    def test_filler_combined(self):
        actions = ["take key", "look"]
        assert parse_action("I'll take the key", actions) == "take key"

    def test_filler_with_target(self):
        actions = ["use scroll on gate", "look"]
        assert parse_action("use the scroll on the gate", actions) == "use scroll on gate"


class TestSubstringMatchLongestFirst:
    """Verify that longest-first substring matching prevents ambiguous matches."""

    def test_longer_action_preferred(self):
        # "take gem" is a substring of output, but so might shorter matches
        # — longest action should win
        actions = ["take", "take gem"]
        assert parse_action("I want to take gem", actions) == "take gem"

    def test_no_false_substring_match(self):
        actions = ["move north", "move south"]
        assert parse_action("go east", actions) is None

    def test_substring_in_longer_output(self):
        actions = ["look", "take torch", "move east"]
        assert parse_action("maybe I should take torch now", actions) == "take torch"


class TestEdgeCases:
    def test_empty_output(self):
        assert parse_action("", ["look", "take key"]) is None

    def test_single_valid_action(self):
        assert parse_action("look", ["look"]) == "look"

    def test_mixed_flat_and_parameterized(self):
        """If a puzzle somehow mixes formats, parsing should still work."""
        actions = ["move_north", "take key", "look"]
        assert parse_action("take key", actions) == "take key"
        assert parse_action("move_north", actions) == "move_north"
