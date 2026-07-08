"""Run a constrained agent through one episode."""

import argparse

from llama_cpp import Llama

from agents.constrained import (
    ConstrainedAgent,
    ConstrainedRegexAgent,
)
from agents.game_loop import run_episode
from run_experiment import PUZZLE_REGISTRY
from config import MODEL_REPO, MODEL_FILE, MODEL_CTX, MAX_STEPS_PER_EPISODE

CONSTRAINT_AGENTS = {
    "choice": ConstrainedAgent,
    "regex": ConstrainedRegexAgent,
}

parser = argparse.ArgumentParser(description="Run constrained agent for one episode")
parser.add_argument("--puzzle", type=str, default="easy_linear_flat",
                    choices=list(PUZZLE_REGISTRY.keys()),
                    help="Puzzle to run (default: easy_linear_flat)")
parser.add_argument("--constraint-type", type=str, default="choice",
                    choices=list(CONSTRAINT_AGENTS.keys()),
                    help="Constraint type (default: choice)")
args = parser.parse_args()

print(f"Loading model: {MODEL_REPO}/{MODEL_FILE}")
llm = Llama.from_pretrained(
    repo_id=MODEL_REPO,
    filename=MODEL_FILE,
    n_ctx=MODEL_CTX,
    n_gpu_layers=-1,
    verbose=False,
)

agent = CONSTRAINT_AGENTS[args.constraint_type](llm)
puzzle = PUZZLE_REGISTRY[args.puzzle]()

print(f"Running episode on {puzzle.name} (constraint: {args.constraint_type})...\n")
result = run_episode(agent, puzzle, max_steps=MAX_STEPS_PER_EPISODE)

for s in result.steps:
    print(f"Step {s.step_number}: {s.action_taken}")

print()
print("=" * 50)
print(f"Success: {result.success}")
print(f"Total steps: {len(result.steps)}")
print(f"Parse failures: {result.parse_failures}")
print(f"Illegal actions: {result.illegal_actions}")
print(f"Total reward: {result.total_reward}")
