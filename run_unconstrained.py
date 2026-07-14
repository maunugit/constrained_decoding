"""Run the unconstrained agent through one episode to see how it performs."""

import argparse

from agents.unconstrained import UnconstrainedAgent
from agents.game_loop import run_episode
from run_experiment import PUZZLE_REGISTRY
from config import (
    DEFAULT_MODEL_SEED,
    MAX_STEPS_PER_EPISODE,
)
from model_artifact import load_local_model

parser = argparse.ArgumentParser(description="Run unconstrained agent for one episode")
parser.add_argument("--puzzle", type=str, default="easy_linear_flat",
                    choices=list(PUZZLE_REGISTRY.keys()),
                    help="Puzzle to run (default: easy_linear_flat)")
parser.add_argument("--seed", type=int, default=DEFAULT_MODEL_SEED,
                    help="Episode sampler seed")
args = parser.parse_args()

print("Resolving and checksumming configured model...")
llm, model_artifact = load_local_model(args.seed)
print(f"Model SHA-256: {model_artifact['sha256']}")

agent = UnconstrainedAgent(llm)
puzzle = PUZZLE_REGISTRY[args.puzzle]()

print(f"Running episode on {puzzle.name}...\n")
result = run_episode(
    agent,
    puzzle,
    max_steps=MAX_STEPS_PER_EPISODE,
    seed=args.seed,
)

# Print step-by-step
for s in result.steps:
    status = ""
    if s.agent_result.parsed_action is None:
        status = "PARSE FAIL"
    elif s.action_taken is None:
        status = "ILLEGAL"
    else:
        status = f"OK -> {s.action_taken}"

    print(f"Step {s.step_number}: [{status}]")
    print(f"  Raw output: {s.agent_result.raw_output[:100]}")
    print()

# Summary
print("=" * 50)
print(f"Success: {result.success}")
print(f"Total steps: {len(result.steps)}")
print(f"Episode seed: {result.episode_seed}")
print(f"Parse failures: {result.parse_failures}")
print(f"Illegal actions: {result.illegal_actions}")
print(f"Total reward: {result.total_reward}")
