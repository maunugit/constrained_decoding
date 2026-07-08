# Constrained Agents

Master's thesis codebase for evaluating hard-constrained decoding in deterministic text environments.

The project compares local and frontier large language models under three action-generation conditions:

- `unconstrained`: free text generation followed by action parsing
- `choice`: hard-constrained decoding with `Choice(valid_actions)`
- `regex`: hard-constrained decoding with an exact regex over valid actions
- `random_valid`: optional non-LLM baseline that samples uniformly from valid actions

The goal is to measure parseability, legality, task success, and decision quality separately.

## Active Benchmark

The active benchmark suite contains six core puzzles plus one stress test:

```text
easy_linear_flat
easy_linear_param
medium_branching_flat
medium_branching_param
medium_backtracking_flat
medium_backtracking_param
hard_planning_flat
```

The core design is documented in `BENCHMARK_SUITE.md`.

## Quickstart

Run tests:

```bash
uv run pytest tests/ -q
```

Run one comparison:

```bash
uv run python run_experiment.py --puzzle easy_linear_flat --constraint-type choice --episodes 20 2>/dev/null
```

Add a hardware note to the saved JSON log:

```bash
uv run python run_experiment.py --puzzle all --episodes 20 --hardware-note "MacBook M4 16GB" 2>/dev/null
```

Run all active puzzles:

```bash
uv run python run_experiment.py --puzzle all --constraint-type choice --episodes 20 2>/dev/null
```

Include the random valid-action baseline in a comparison:

```bash
uv run python run_experiment.py --puzzle medium_backtracking_param --constraint-type regex --episodes 20 --include-random 2>/dev/null
```

Run only the random baseline without loading the local model:

```bash
uv run python run_experiment.py --puzzle all --episodes 100 --random-only --random-seed 123
```

Run a parameterized puzzle with regex constraints:

```bash
uv run python run_experiment.py --puzzle medium_backtracking_param --constraint-type regex --episodes 20 2>/dev/null
```

Run a Claude/Anthropic curiosity baseline:

```bash
uv run python run_anthropic.py --puzzle medium_branching_param --episodes 5
```

Analyze the latest log:

```bash
uv run python analyze.py --no-plots
```

Export thesis-friendly result tables:

```bash
uv run python export_results.py --all
```

Generate analysis plots:

```bash
uv run python analyze.py
```

## Model Configuration

Defaults live in `config.py`:

```text
MODEL_REPO=bartowski/Qwen2.5-7B-Instruct-GGUF
MODEL_FILE=Qwen2.5-7B-Instruct-Q4_K_M.gguf
MODEL_CTX=2048
```

These can be overridden with environment variables, which is useful for rented GPU runs:

```bash
MODEL_REPO=... MODEL_FILE=... MODEL_CTX=4096 uv run python run_experiment.py --puzzle all --episodes 20
```

For the optional Anthropic API baseline, set these in a local `.env` file:

```text
ANTHROPIC_API_KEY=...
ANTHROPIC_MODEL=...
```

Experiment logs include model repo, model file, context length, backend, generation settings, prompt version/text, parser version, history window, hardware note, puzzle family, action representation, constraint type, episode count, and max step budget.

## Repository Map

```text
agents/                 agent interfaces, unconstrained agent, constrained agents
environment/            state model, puzzle interface, benchmark puzzles, BFS solver
tests/                  unit tests for actions, puzzles, parser, and solver
logs/                   experiment JSON logs and generated plots
legacy/                 archived pilot puzzles and removed experimental constraint notes
run_experiment.py       main experiment runner
run_constrained.py      single constrained episode runner
run_unconstrained.py    single unconstrained episode runner
run_anthropic.py        optional Anthropic API unconstrained baseline runner
analyze.py              log analysis and plotting
export_results.py       export JSON logs to CSV/Markdown result tables
BENCHMARK_SUITE.md      benchmark methodology/specification
AGENTS.md               detailed repo context for coding agents
```

## Notes

Use `2>/dev/null` when running model-backed commands if llama.cpp or Metal logs are noisy.

The active methodology intentionally focuses on exact validity constraints (`choice` and `regex`). Earlier `combo_regex` and `cfg` prototypes are documented in `legacy/experimental_constraints.md`.

`run_anthropic.py` is intentionally separate from the local constrained benchmark. It is useful for comparing against a frontier model, but it is logged as `anthropic_unconstrained` because it still uses free text plus post-hoc action parsing.
