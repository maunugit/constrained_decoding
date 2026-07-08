"""Smoke test: verify Outlines CFG constraint works with llama-cpp-python.

Tests both API styles (new-style Generator + CFG, and older generate.cfg)
to determine which one works with the llamacpp backend.
"""

import outlines
from llama_cpp import Llama

MODEL_REPO = "bartowski/Qwen2.5-7B-Instruct-GGUF"
MODEL_FILE = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"

print(f"Loading model: {MODEL_REPO}/{MODEL_FILE}")

llm = Llama.from_pretrained(
    repo_id=MODEL_REPO,
    filename=MODEL_FILE,
    n_ctx=2048,
    n_gpu_layers=-1,
    verbose=False,
)

model = outlines.from_llamacpp(llm)

# Simple grammar that accepts exactly three action strings
test_grammar = r"""
?start: action
action: "look" | "move north" | "take key"
"""

prompt = (
    "You are in a dark room. There is a key on the floor. "
    "Choose one action from: look, move north, take key. "
    "Respond with only the action."
)

# --- Try new-style API first (outlines.Generator + CFG) ---
print("\n--- Attempt 1: outlines.Generator + CFG ---")
try:
    from outlines.types.dsl import CFG
    generator = outlines.Generator(model, CFG(test_grammar))
    result = generator(prompt)
    print(f"Result: {result!r}")
    assert result in ["look", "move north", "take key"], f"Unexpected output: {result}"
    print("NEW-STYLE API WORKS!")
except Exception as e:
    print(f"Failed: {type(e).__name__}: {e}")

# --- Try older generate.cfg API ---
print("\n--- Attempt 2: outlines.generate.cfg ---")
try:
    generator = outlines.generate.cfg(model, test_grammar)
    result = generator(prompt)
    print(f"Result: {result!r}")
    assert result in ["look", "move north", "take key"], f"Unexpected output: {result}"
    print("OLD-STYLE API WORKS!")
except Exception as e:
    print(f"Failed: {type(e).__name__}: {e}")

print("\nSmoke test complete.")
