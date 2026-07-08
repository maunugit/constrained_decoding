"""Phase 0 smoke test: verify Outlines + Qwen2.5-7B-GGUF works with dynamic choice constraints."""

import outlines
from outlines.types import Choice
from llama_cpp import Llama

MODEL_REPO = "bartowski/Qwen2.5-7B-Instruct-GGUF"
MODEL_FILE = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"

print(f"Loading model: {MODEL_REPO}/{MODEL_FILE}")

"""
This code snippet asks for a Hugging Face repo + filename
llama-cpp-python checks the local Hugging Face cache
If the file is there, it uses it
If not, it downloads it
"""
llm = Llama.from_pretrained(
    repo_id=MODEL_REPO,
    filename=MODEL_FILE,
    n_ctx=2048,
    n_gpu_layers=-1,
    verbose=False,
)

model = outlines.from_llamacpp(llm)

# Simulate dynamic valid actions like the environment would provide
valid_actions_state_1 = ["move_north", "move_south", "look", "take_key"]
valid_actions_state_2 = ["move_north", "move_east", "look", "unlock_chest"]

prompt_1 = (
    "You are in a dark room. There is a key on the floor. "
    "Choose one action from: move_north, move_south, look, take_key. "
    "Respond with only the action name."
)

print("\n--- State 1: key available ---")
print(f"Valid actions: {valid_actions_state_1}")
generator_1 = outlines.Generator(model, Choice(valid_actions_state_1))
result_1 = generator_1(prompt_1)
print(f"Model chose: {result_1}")
assert result_1 in valid_actions_state_1, f"Invalid action: {result_1}"
print("Action is valid")

prompt_2 = (
    "You are in a hallway. There is a locked chest here. "
    "Choose one action from: move_north, move_east, look, unlock_chest. "
    "Respond with only the action name."
)

print("\n--- State 2: different valid actions ---")
print(f"Valid actions: {valid_actions_state_2}")
generator_2 = outlines.Generator(model, Choice(valid_actions_state_2))
result_2 = generator_2(prompt_2)
print(f"Model chose: {result_2}")
assert result_2 in valid_actions_state_2, f"Invalid action: {result_2}"
print("Action is valid")

print("\nSmoke test passed! Outlines + Qwen2.5-7B-GGUF working with dynamic constraints.")
