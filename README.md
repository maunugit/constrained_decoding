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
uv run python run_experiment.py --puzzle medium_branching_flat --episodes 5 --model-seed 123 --run-name branching-pilot 2>/dev/null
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
```

The API baseline is pinned by default to `claude-sonnet-4-6`. The final command
also passes this model ID explicitly; `ANTHROPIC_MODEL` remains available only
as an intentional override.

Experiment logs include model repo, model file, context length, backend, generation settings, prompt version/text, parser version and scope, the puzzle-wide action space, history window, hardware note, puzzle family, action representation, constraint type and scope, the guarantees of each condition, episode count, and max step budget. Per-step and summary records distinguish exact canonical output, parser recovery, true parse failure, recognized-but-illegal action, and applied legal action.

## Final Experiment Provenance

Every main or Anthropic experiment invocation now has one UTC `run_id` shared
by all puzzle logs produced by `--puzzle all`. The runner records:

- Git commit, dirty status, and changed paths at run start
- SHA-256 of `uv.lock`
- exact CLI arguments and parsed configuration
- UTC start time
- explicit generation settings for each model backend
- deterministic episode seed schedules for local llama.cpp conditions; the
  Anthropic logs instead record that the provider API does not support an
  equivalent sampling seed
- resolved model repository revision and GGUF SHA-256 for local-model runs
- a content-addressed snapshot of each puzzle's reachable transition graph,
  observations, valid actions, rewards, goals, solver distances, and policy

The puzzle snapshot allows analysis to replay the environment stored in the log
instead of silently using a later puzzle implementation. Unknown puzzles now
fail analysis rather than falling back to another environment. Legacy logs
without snapshots remain available for exploratory analysis but emit a warning.

### Final experiment runbook

The frozen final design uses 20 episodes per condition and fresh local-model
seeds `10000` through `10019`. The same seed block is used for the 7B and 72B
models. With nine active puzzle renderings and three model-backed conditions,
one model command runs `20 x 9 x 3 = 540` episodes. The random baseline is run
once separately rather than duplicated inside both model runs.

First commit the definitive source, tag that commit, and check out the tag on
the experiment machine. Final output should initially be written outside the
Git checkout. Otherwise the first artifact run makes the worktree dirty and a
subsequent `--require-clean` command will refuse to start.

```bash
git status --short                  # must print nothing
git describe --tags --exact-match   # should print thesis-experiments-v1

export FINAL_ROOT="$HOME/constrained_agents_final_thesis-experiments-v1"
mkdir -p "$FINAL_ROOT"
```

On an NVIDIA Vast.ai machine, install the locked environment and rebuild the
locked `llama-cpp-python` version with CUDA support. This follows the upstream
[`GGML_CUDA` installation method](https://github.com/abetlen/llama-cpp-python#cuda).

```bash
uv sync --frozen

CMAKE_ARGS="-DGGML_CUDA=on" \
uv pip install --reinstall --no-cache llama-cpp-python==0.3.16

nvidia-smi
uv run pytest tests/ -q
git status --short                  # must still print nothing
```

Before the paid full run, use a non-final seed for one 72B smoke episode. This
also downloads and checksums the model before the long benchmark starts:

```bash
MODEL_REPO=bartowski/Qwen2.5-72B-Instruct-GGUF \
MODEL_FILE=Qwen2.5-72B-Instruct-Q4_K_M.gguf \
MODEL_REVISION=d43fd973131bce821f41e2df3c78c6fe15c5627a \
MODEL_LOCAL_PATH= \
MODEL_CTX=2048 \
uv run python run_experiment.py \
  --puzzle easy_linear_flat \
  --episodes 1 \
  --model-seed 900000 \
  --run-name vast-72b-smoke
```

Run the final Qwen2.5-7B experiment:

```bash
MODEL_REPO=bartowski/Qwen2.5-7B-Instruct-GGUF \
MODEL_FILE=Qwen2.5-7B-Instruct-Q4_K_M.gguf \
MODEL_REVISION=8911e8a47f92bac19d6f5c64a2e2095bd2f7d031 \
MODEL_LOCAL_PATH= \
MODEL_CTX=2048 \
uv run python run_experiment.py \
  --puzzle all \
  --episodes 20 \
  --model-seed 10000 \
  --require-clean \
  --hardware-note "Vast.ai NVIDIA H200 NVL 140GB; CUDA; full GPU offload requested" \
  --output-dir "$FINAL_ROOT/final_qwen2.5_7b_q4km"
```


Run the matching Qwen2.5-72B experiment. Q4_K_M is a single approximately
47.4 GB GGUF; an 80 GB GPU is recommended so the model and runtime overhead fit
comfortably in VRAM.

```bash
MODEL_REPO=bartowski/Qwen2.5-72B-Instruct-GGUF \
MODEL_FILE=Qwen2.5-72B-Instruct-Q4_K_M.gguf \
MODEL_REVISION=d43fd973131bce821f41e2df3c78c6fe15c5627a \
MODEL_LOCAL_PATH= \
MODEL_CTX=2048 \
uv run python run_experiment.py \
  --puzzle all \
  --episodes 20 \
  --model-seed 10000 \
  --require-clean \
  --hardware-note "Vast.ai NVIDIA 80GB GPU; CUDA" \
  --output-dir "$FINAL_ROOT/final_qwen2.5_72b_q4km"
```

Run the random valid-action baseline separately. It does not load a model and
can be run locally without renting a GPU:

```bash
uv run python run_experiment.py \
  --puzzle all \
  --episodes 20 \
  --random-only \
  --random-seed 20000 \
  --require-clean \
  --output-dir "$FINAL_ROOT/final_random_valid"
```

Run the optional pinned Claude Sonnet 4.6 unconstrained reference separately:

```bash
uv run python run_anthropic.py \
  --puzzle all \
  --episodes 20 \
  --model claude-sonnet-4-6 \
  --require-clean \
  --output-dir "$FINAL_ROOT/final_claude_sonnet_4_6"
```

The runner writes an immutable-selection manifest containing the exact relative
log paths and their checksums. Use the manifest inside each final run directory,
not `--all` or a directory-wide log glob, for final tables. For example:

```bash
MANIFEST=$(find "$FINAL_ROOT/final_qwen2.5_7b_q4km" \
  -maxdepth 1 -name 'run_manifest_*.json' -print -quit)

uv run python export_results.py \
  --manifest "$MANIFEST" \
  --format both \
  --output-dir "$FINAL_ROOT/final_qwen2.5_7b_q4km/exports"
```

The exporter verifies every selected log and creates an additional export
manifest containing the input and output checksums. After every run and export
is complete, copy the complete final directories into `artifacts/`, verify the
checksums again through their manifests, and commit or publish them unchanged as
the thesis data release. The dated directories under `logs/` remain ignored and
are only for pilots and smoke runs.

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
