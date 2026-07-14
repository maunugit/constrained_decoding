"""Run a constrained agent through one episode."""

import argparse

from agents.constrained import ChoiceAgent, ChoiceScope
from agents.game_loop import run_episode
from run_experiment import PUZZLE_REGISTRY
from config import (
    DEFAULT_MODEL_SEED,
    MAX_STEPS_PER_EPISODE,
)
from model_artifact import load_local_model

CHOICE_CONDITIONS: dict[str, ChoiceScope] = {
    "canonical_choice": "canonical",
    "state_valid_choice": "state_valid",
}

parser = argparse.ArgumentParser(description="Run constrained agent for one episode")
parser.add_argument("--puzzle", type=str, default="easy_linear_flat",
                    choices=list(PUZZLE_REGISTRY.keys()),
                    help="Puzzle to run (default: easy_linear_flat)")
parser.add_argument(
    "--condition",
    type=str,
    default="state_valid_choice",
    choices=list(CHOICE_CONDITIONS.keys()),
    help="Choice constraint-tightness condition (default: state_valid_choice)",
)
parser.add_argument("--seed", type=int, default=DEFAULT_MODEL_SEED,
                    help="Episode sampler seed")
args = parser.parse_args()

print("Resolving and checksumming configured model...")
llm, model_artifact = load_local_model(args.seed)
print(f"Model SHA-256: {model_artifact['sha256']}")

agent = ChoiceAgent(llm, scope=CHOICE_CONDITIONS[args.condition])
puzzle = PUZZLE_REGISTRY[args.puzzle]()

print(f"Running episode on {puzzle.name} (condition: {args.condition})...\n")
result = run_episode(
    agent,
    puzzle,
    max_steps=MAX_STEPS_PER_EPISODE,
    seed=args.seed,
)

for s in result.steps:
    print(
        f"Step {s.step_number}: output={s.agent_result.raw_output!r}, "
        f"applied={s.action_taken!r}, legal={s.was_legal}"
    )

print()
print("=" * 50)
print(f"Success: {result.success}")
print(f"Total steps: {len(result.steps)}")
print(f"Episode seed: {result.episode_seed}")
print(f"Parse failures: {result.parse_failures}")
print(f"Illegal actions: {result.illegal_actions}")
print(f"Total reward: {result.total_reward}")
