"""Prompt variants for Experiment 2 (reduced action information).

``exp1`` reproduces the Experiment 1 prompt exactly (same template, same
history formatting). The Experiment 2 variants change only the action block:

* ``L0`` - current valid actions, as in Experiment 1 (feedback is added by the
  game loop, not here, so L0 is byte-identical to exp1 when no feedback line
  is present).
* ``L1`` - every action that exists in the puzzle (the puzzle-wide canonical
  space, i.e. Canonical Choice's admitted set), marked as not all currently
  possible: removes current-legality information only.
* ``L2`` - only the action *format*, derived from the puzzle-wide action space.

Environment feedback after failed attempts is appended to the observation by
``agents.game_loop.run_episode`` and therefore reaches every condition alike.
"""

from environment.action_language import ACTION_GRAMMAR_VERSION, describe_action_language

from agents.unconstrained import PROMPT_TEMPLATE, PROMPT_VERSION, format_history

PROMPT_VARIANTS = ("exp1", "L0", "L1", "L2")

PROMPT_TEMPLATE_L1 = """\
You are an agent solving a puzzle. You must find and collect treasure.
Strategy: explore new rooms, pick up items, use items to unlock things.
Avoid repeating the same action. Prioritize unexplored exits and interactions over looking.

Current observation:
{observation}

{history_section}\
Actions that exist in this puzzle (not all of them are possible at every moment): {action_space}

Choose exactly one action that is possible now. Respond with ONLY the action name, nothing else."""

PROMPT_TEMPLATE_L2 = """\
You are an agent solving a puzzle. You must find and collect treasure.
Strategy: explore new rooms, pick up items, use items to unlock things.
Avoid repeating the same action. Prioritize unexplored exits and interactions over looking.

Current observation:
{observation}

{history_section}\
Action format: {action_grammar}

Choose exactly one action that is possible now. Respond with ONLY the action, nothing else."""

PROMPT_VERSIONS = {
    "exp1": PROMPT_VERSION,
    "L0": "puzzle_agent_v2_L0_valid_list",
    "L1": "puzzle_agent_v2_L1_action_vocabulary",
    "L2": "puzzle_agent_v2_L2_action_grammar",
}
PROMPT_TEMPLATES = {
    "exp1": PROMPT_TEMPLATE,
    "L0": PROMPT_TEMPLATE,
    "L1": PROMPT_TEMPLATE_L1,
    "L2": PROMPT_TEMPLATE_L2,
}


def build_prompt(
    variant: str,
    observation: str,
    valid_actions: list[str],
    action_space: list[str] | None,
    recent_actions: list[str],
) -> str:
    """Render the prompt for one decision. ``recent_actions`` is already windowed."""
    history_section = format_history(recent_actions)
    if variant in ("exp1", "L0"):
        return PROMPT_TEMPLATE.format(
            observation=observation,
            history_section=history_section,
            valid_actions=", ".join(valid_actions),
        )
    if variant == "L1":
        if action_space is None:
            raise ValueError("The L1 prompt needs the puzzle-wide action space")
        return PROMPT_TEMPLATE_L1.format(
            observation=observation,
            history_section=history_section,
            action_space=", ".join(action_space),
        )
    if variant == "L2":
        if action_space is None:
            raise ValueError("The L2 prompt needs the puzzle-wide action space")
        return PROMPT_TEMPLATE_L2.format(
            observation=observation,
            history_section=history_section,
            action_grammar=describe_action_language(action_space),
        )
    raise ValueError(f"Unknown prompt variant: {variant!r}")


def prompt_variant_metadata(variant: str) -> dict:
    """Metadata stored in experiment logs for the chosen variant."""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant: {variant!r}")
    meta = {
        "prompt_variant": variant,
        "prompt_version": PROMPT_VERSIONS[variant],
        "prompt_template": PROMPT_TEMPLATES[variant],
    }
    if variant == "L2":
        meta["action_grammar_version"] = ACTION_GRAMMAR_VERSION
    return meta
