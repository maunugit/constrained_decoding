# Constrained Agents

Master's thesis codebase for evaluating hard-constrained decoding in deterministic text environments.

The main local-model experiment compares three action-generation conditions:

- `unconstrained`: free text generation followed by action parsing
- `canonical_choice`: `Choice(action_space)`, guaranteeing an exact canonical
  action while still permitting actions that are illegal in the current state
- `state_valid_choice`: `Choice(valid_actions)`, guaranteeing an exact canonical
  action that is also currently legal
- `random_valid`: optional non-LLM baseline that samples uniformly from valid actions

The goal is to measure exact output compliance, parseability, state legality,
task success, and decision quality separately. Unconstrained outputs are parsed
against the puzzle-wide canonical action space; legality is then checked against
the smaller action set valid in the current state.

## Active Benchmark

The active benchmark suite contains eight core puzzle renderings plus one stress test:

```text
easy_linear_flat
easy_linear_param
medium_branching_flat
medium_branching_param
medium_backtracking_flat
medium_backtracking_param
moderate_legality_flat
moderate_legality_param
hard_planning_flat
```

The core design is documented in [BENCHMARK_SUITE.md](BENCHMARK_SUITE.md).

The eight core puzzle names represent four matched task families, not eight
independent environments. Each family has flat and parameterized renderings of
the same transition system. Repeated episodes quantify decoding variability on
those fixed renderings rather than variability across unseen tasks. Results
should therefore be reported per family, with representation effects treated
as paired comparisons and uncertainty described as uncertainty over episode
seeds. The full estimand, unit-of-analysis guidance, and external-validity
limitation are documented in
[Scope of Inference and Unit of Analysis](BENCHMARK_SUITE.md#scope-of-inference-and-unit-of-analysis).

## Quickstart

Run tests:

```bash
uv run pytest tests/ -q
```

Run one comparison:

```bash
uv run python run_experiment.py --puzzle easy_linear_flat --episodes 10 --model-seed 123 --run-name easy-pilot 2>/dev/null
```

```bash
uv run python run_experiment.py --puzzle medium_branching_flat --episodes 5 --model-seed 123 --run-name easy-pilot 2>/dev/null
```

Exploratory runs are automatically grouped by UTC date and invocation:

```text
logs/
  2026-07-10/
    easy-pilot_20260710T153012Z_a1b2c3d4/
      experiment_<run-id>_easy_linear_flat.json
      run_manifest_<run-id>.json
```

Without `--run-name`, the unique run ID is used as the folder name. Each
`--puzzle all` invocation therefore keeps its puzzle logs and manifest together,
even when several benchmarks are run on the same day. `--output-dir` bypasses
the automatic hierarchy and uses the supplied path exactly, which is useful for
named final artifact directories.

### Quick five-episode experiments

The family aliases below run both the flat and parameterized renderings when
both exist. `--episodes 5` means five episodes **per decoding condition and per
rendering**, rather than five episodes in total.

Easy Linear family:

```bash
uv run python run_experiment.py --puzzle easy_linear --episodes 5 --run-name quick-easy 2>/dev/null
```

Medium Branching family:

```bash
uv run python run_experiment.py --puzzle medium_branching --episodes 5 --run-name quick-branching 2>/dev/null
```

Medium Backtracking family:

```bash
uv run python run_experiment.py --puzzle medium_backtracking --episodes 5 --run-name quick-backtracking 2>/dev/null
```

Moderate Legality family:

```bash
uv run python run_experiment.py --puzzle moderate_legality --episodes 5 --run-name quick-legality 2>/dev/null
```

Hard Planning stress test (currently flat only):

```bash
uv run python run_experiment.py --puzzle hard_planning --episodes 5 --run-name quick-hard 2>/dev/null
```

For the fastest check, select only one rendering. For example:

```bash
# Easy flat sanity check: 3 model conditions × 5 episodes
uv run python run_experiment.py --puzzle easy_linear_flat --episodes 5 --run-name quick-easy-flat 2>/dev/null

# Parameterized branching check: 3 model conditions × 5 episodes
uv run python run_experiment.py --puzzle medium_branching_param --episodes 5 --run-name quick-branching-param 2>/dev/null

# Flat legality-pressure check: 3 model conditions × 5 episodes
uv run python run_experiment.py --puzzle moderate_legality_flat --episodes 5 --run-name quick-legality-flat 2>/dev/null
```

For a minimal pipeline smoke check, use one episode on the easy flat puzzle:

```bash
uv run python run_experiment.py --puzzle easy_linear_flat --episodes 1 --run-name smoke 2>/dev/null
```

Add a hardware note to the saved JSON log:

```bash
uv run python run_experiment.py --puzzle all --episodes 20 --hardware-note "MacBook M4 16GB" 2>/dev/null
```

Run all active puzzles:

```bash
uv run python run_experiment.py --puzzle all --episodes 20 2>/dev/null
```

Include the random valid-action baseline in a comparison:

```bash
uv run python run_experiment.py --puzzle medium_backtracking_param --episodes 20 --include-random 2>/dev/null
```

Run only the random baseline without loading the local model:

```bash
uv run python run_experiment.py --puzzle all --episodes 100 --random-only --random-seed 123
```

Run one constrained episode under either Choice scope:

```bash
uv run python run_constrained.py --puzzle medium_backtracking_param --condition canonical_choice 2>/dev/null
uv run python run_constrained.py --puzzle medium_backtracking_param --condition state_valid_choice 2>/dev/null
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
# Publication-facing export from the exact manifest emitted by the runner
uv run python export_results.py \
  --manifest artifacts/final_qwen7b/run_manifest_<run-id>.json \
  --output-dir artifacts/final_qwen7b/exports

# Exploratory only: intentionally scans every pilot and model in logs/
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
MODEL_REVISION=main
MODEL_CTX=2048
MODEL_SEED=123
```

`run_experiment.py` resolves `MODEL_REVISION` to an immutable Hugging Face
commit and records that revision together with the GGUF SHA-256 checksum. Set
`MODEL_LOCAL_PATH` to use a local GGUF instead; the file is still checksummed.

These can be overridden with environment variables, which is useful for rented GPU runs:

```bash
MODEL_REPO=... MODEL_FILE=... MODEL_CTX=4096 uv run python run_experiment.py --puzzle all --episodes 20
```

For the optional Anthropic API baseline, set these in a local `.env` file:

```text
ANTHROPIC_API_KEY=...
ANTHROPIC_MODEL=...
```

Experiment logs include model repo, model file, context length, backend, generation settings, prompt version/text, parser version and scope, the puzzle-wide action space, history window, hardware note, puzzle family, action representation, constraint type and scope, the guarantees of each condition, episode count, and max step budget. Per-step and summary records distinguish exact canonical output, parser recovery, true parse failure, recognized-but-illegal action, and applied legal action.

## Final Experiment Provenance

Every main or Anthropic experiment invocation now has one UTC `run_id` shared
by all puzzle logs produced by `--puzzle all`. The runner records:

- Git commit, dirty status, and changed paths at run start
- SHA-256 of `uv.lock`
- exact CLI arguments and parsed configuration
- UTC start time
- explicit generation settings and episode seed schedules
- resolved model repository revision and GGUF SHA-256 for local-model runs
- a content-addressed snapshot of each puzzle's reachable transition graph,
  observations, valid actions, rewards, goals, solver distances, and policy

The puzzle snapshot allows analysis to replay the environment stored in the log
instead of silently using a later puzzle implementation. Unknown puzzles now
fail analysis rather than falling back to another environment. Legacy logs
without snapshots remain available for exploratory analysis but emit a warning.

For final experiments, first commit the intended source and then write the run
directly to a versioned artifact directory:

```bash
uv run python run_experiment.py \
  --puzzle all \
  --episodes 100 \
  --model-seed 123 \
  --include-random \
  --require-clean \
  --output-dir artifacts/final_qwen7b
```

The runner writes an immutable-selection manifest containing the exact relative
log paths and their checksums. Use that emitted manifest—not `--all` or a manual
glob—for final tables:

```bash
uv run python export_results.py \
  --manifest artifacts/final_qwen7b/run_manifest_<run-id>.json \
  --format both \
  --output-dir artifacts/final_qwen7b/exports
```

The exporter verifies every selected log and creates an additional export
manifest containing the input and output checksums. Commit the complete final
artifact directory or publish it in the thesis data release. The dated run
directories under `logs/` remain ignored and should be treated as the workspace
for pilots and smoke runs.

Local generation settings are passed explicitly rather than inherited from
llama.cpp defaults. A deterministic schedule (`base seed + episode index`) is
used for every model-backed condition, and the shared model sampler is reset at
each episode boundary. Therefore a puzzle's results do not depend on condition
order or on whether it was run alone versus through `--puzzle all`. Logs store
the base seed, full episode seed schedule, generation configuration version,
and the seed attached to every episode.

Logs produced before `experiment_log_v2_provenance` do not contain the complete
source, model, puzzle-snapshot, and run-manifest provenance required for final
results and should be treated as pilot data.

Thesis-facing decision metrics use all attempts, including parse failures and
illegal actions. Efficiency is reported only for successful episodes alongside
an explicitly success-weighted measure. Solver analysis reports regret,
progress, first suboptimal step, and final/best distance to goal. Loop analysis
counts repeated state-attempt pairs in bounded, non-overlapping intervals.
Within-trajectory attempt entropy and full-attempt trajectory diversity are
descriptive diversity measures, not estimates of policy entropy or environment
determinism.

## Repository Map

```text
agents/                 agent interfaces, unconstrained agent, constrained agents
environment/            state model, puzzle interface, benchmark puzzles, BFS solver
tests/                  unit tests for actions, puzzles, parser, and solver
logs/                   dated per-run directories for exploratory logs and plots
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

The active methodology uses one constraint mechanism, Outlines `Choice`, at two
tightness levels. Comparing `unconstrained` with `canonical_choice` isolates
hard canonical-output enforcement; comparing `canonical_choice` with
`state_valid_choice` isolates hard current-state legality enforcement. Exact
Regex enumeration was removed because Outlines compiles `Choice` to the same
regex-alternation constraint, so it was not an independent experimental
condition. Earlier structural-regex and CFG prototypes remain documented in
`legacy/experimental_constraints.md` as historical exploratory work.

`run_anthropic.py` is intentionally separate from the local constrained benchmark. It is useful for comparing against a frontier model, but it is logged as `anthropic_unconstrained` because it still uses free text plus post-hoc action parsing.
