# Benchmark Suite Specification

## Purpose

This benchmark suite evaluates how hard-constrained decoding affects transformer-based agents in deterministic text environments.

The benchmark is designed to separate four concepts that are often blurred together:

1. **Parseability**
   Whether the model output can be mapped to an action in the puzzle-wide
   canonical action language, regardless of whether that action is currently legal.
2. **Legality**
   Whether the parsed action belongs to the smaller action set valid in the
   current environment state.
3. **Task success**
   Whether the agent reaches the puzzle goal within the step budget.
4. **Decision quality**
   Whether legal actions efficiently move the agent toward the goal.

The core thesis claim should not depend on a single puzzle. The suite therefore uses a small family of related deterministic puzzles whose structure varies in controlled ways.

## Scope of Inference and Unit of Analysis

The eight core puzzle names are not eight independent deterministic environments.
They are four underlying transition-system families, each rendered using two
action representations:

```text
easy_linear
  ├── flat
  └── parameterized
medium_branching
  ├── flat
  └── parameterized
medium_backtracking
  ├── flat
  └── parameterized
moderate_legality
  ├── flat
  └── parameterized
```

Within each family, the flat and parameterized variants share the same room
graph, prerequisites, transition structure, and optimal planning problem. They
are matched representations of one task family, not independent task
replicates. Their purpose is to measure whether action representation changes
behavior while holding the underlying environment structure fixed.

Repeated episodes are also not new environment samples. They repeat a fixed
puzzle and prompt under different decoding seeds. These repetitions estimate
sampling variability for the specified model and decoding configuration on
that puzzle; they do not estimate variability across unseen puzzles, layouts,
stories, or dependency structures.

The relevant units must therefore be kept distinct:

| Unit | What varies | What it supports |
| --- | --- | --- |
| Puzzle family | Transition and dependency structure | Limited evidence about behavior across task structures |
| Action representation | Flat versus parameterized syntax within one family | A matched representation comparison |
| Episode seed | Model sampling on one fixed puzzle rendering | Monte Carlo uncertainty for that specific condition and puzzle |

The core benchmark contains four independent matched task families. The
unpaired `hard_planning_flat` environment is reported separately as a stress
test rather than counted as another matched core replicate.

The intended estimand is:

> The expected behavioral effect of canonical-action and state-valid
> constrained decoding, for the specified model, prompt, generation
> configuration, and episode budget, over decoding randomness on these four
> hand-authored deterministic puzzle families under flat and parameterized
> action representations.

This supports strong within-puzzle comparisons between decoding conditions and
matched analyses of representation effects. It does not by itself justify a
claim about average performance over deterministic environments in general.
External-validity claims must therefore remain explicitly limited to the
implemented task families.

Results should be reported per family, with flat and parameterized variants
shown as matched measurements. Uncertainty intervals and paired condition
contrasts should use episode seeds as the sampling blocks and must be described
as uncertainty over decoding randomness, not uncertainty over unseen tasks.
The eight core renderings must not be pooled in an analysis that treats them as
eight independent task replicates. A descriptive aggregate may be reported if it
is clearly identified as an equally weighted summary of four matched families.
Adding independently varied task instances would broaden external validity, but
is not required for the core within-puzzle causal comparison.

## Benchmark Requirements

Every benchmark puzzle must satisfy these requirements:

1. The environment is deterministic. Given the same state and action, the resulting transition is always identical.
2. The legal action set is explicit and computable from the current state.
3. The observation provides all information needed to solve the task. Solutions must not require hidden state, random events, or outside world knowledge.
4. A known optimal solution exists and is exposed through `Puzzle.optimal_sequence`.
5. The BFS solver must be able to compute distance-to-goal and an optimal policy from every reachable state.
6. Legal but suboptimal actions must exist in the medium and hard puzzles.
7. At least one task family must have both flat and parameterized action variants with the same underlying state-transition structure.
8. The suite must include tasks that are simple enough for a small local model to solve and tasks that expose the limits of legality-only constraints.

The evaluation pipeline, not the environment alone, distinguishes exact
canonical outputs, parser-recovered outputs, non-parseable outputs,
parseable-but-illegal actions, legal-but-suboptimal actions, and successful behavior.

## Action Representations

The final benchmark uses two action representations.

### Flat Actions

Flat actions are single strings with underscores.

Examples:

```text
move_north
take_key
use_key
open_chest
```

Flat actions are evaluated under both puzzle-wide canonical Choice and
current-state-valid Choice constraints.

### Parameterized Actions

Parameterized actions use the canonical format implemented in `environment/action_format.py`.

Allowed forms:

```text
verb
verb object
verb object on target
```

Examples:

```text
look
move north
take key
use key on door
open chest
```

Parameterized actions are evaluated under the same two Choice scopes as flat
actions. This keeps the decoding mechanism fixed while testing whether action
representation interacts with constraint tightness.

## Difficulty Dimensions

Puzzle difficulty is defined structurally, not by story flavor.

The benchmark varies these dimensions:

| Dimension | Meaning |
| --- | --- |
| Optimal path length | Number of actions in the shortest solution |
| Branching factor | Number of legal actions available per state |
| Dependency depth | Number of prerequisite actions before the goal can be reached |
| Distractor actions | Legal actions that do not help solve the puzzle |
| Dead ends | Paths that are legal but require returning |
| Backtracking | Whether the optimal solution requires returning to a previous area |
| Action representation | Flat vs parameterized action strings |

The suite should avoid puzzles where all agents always succeed or always fail, except for explicit sanity checks and stress tests.

## Core Benchmark Suite

The final thesis benchmark contains eight core puzzle renderings: four task
families, each implemented in flat and parameterized form.

### 1. Easy Linear

Names:

```text
easy_linear_flat
easy_linear_param
```

Purpose:

This is the sanity-check task. It verifies that the model, prompt, environment, game loop, constraints, logging, and analysis pipeline work end to end.

Structure:

| Property | Target |
| --- | --- |
| Rooms | 3 |
| Optimal path length | 5-6 actions |
| Dependency depth | 1 required item or unlock |
| Branching | Low |
| Distractors | 0-1 |
| Backtracking | No |
| Expected result | Most reasonable agents should solve it |

Recommended task pattern:

```text
start room -> middle room -> goal room
take key -> move -> unlock/open container -> take treasure
```

This family is implemented as `easy_linear_flat` and `easy_linear_param`.

### 2. Medium Branching

Names:

```text
medium_branching_flat
medium_branching_param
```

Purpose:

This task tests whether constrained decoding improves legality while still leaving meaningful legal decision-making. The agent must choose between useful actions and legal distractors.

Structure:

| Property | Target |
| --- | --- |
| Rooms | 5 |
| Optimal path length | 6-8 actions |
| Dependency depth | 1-2 required interactions |
| Branching | Medium |
| Distractors | 2-3 |
| Dead ends | 1 |
| Backtracking | Not required on the optimal path |
| Expected result | Small models should sometimes solve it, but suboptimal legal actions should be common |

Recommended task pattern:

```text
start room has two or three exits
one side path is a dead end or distractor room
main path contains required item
goal room requires using the item before taking the goal object
```

This family is implemented as `medium_branching_flat` and `medium_branching_param`.

### 3. Medium Backtracking

Names:

```text
medium_backtracking_flat
medium_backtracking_param
```

Purpose:

This is the most important core task family. It tests whether agents can select legal actions that support a short multi-step plan. The required item is in a side branch, and the agent must return to the main path before progressing.

Structure:

| Property | Target |
| --- | --- |
| Rooms | 5-6 |
| Optimal path length | 8-10 actions |
| Dependency depth | 2 required interactions |
| Branching | Medium |
| Distractors | 2-4 |
| Dead ends | 1-2 |
| Backtracking | Required |
| Expected result | This should be the main discriminative puzzle for 7B-scale models |

Recommended task pattern:

```text
start room branches to required key room and progress room
agent must visit key room, take key, return to start or hub
agent then unlocks a door or case in the progress branch
agent performs one final interaction before taking the goal object
```

This family is implemented as `medium_backtracking_flat` and `medium_backtracking_param`.

### 4. Moderate Legality

Names:

```text
moderate_legality_flat
moderate_legality_param
```

Purpose:

This task creates sustained pressure to select recognized but currently
illegal actions. A locked treasure chest is visible in the starting foyer, so
later-stage commands remain salient before their prerequisites are satisfied.
The agent must retrieve a crowbar, use it to open a study cabinet, take the key,
return to the foyer, unlock and open the chest, and take the treasure.

Structure:

| Property | Implemented value |
| --- | --- |
| Rooms | 4 |
| Optimal path length | 10 actions |
| Dependency depth | Crowbar -> cabinet -> key -> unlock -> open -> treasure |
| Branching | Three branches from the starting foyer |
| Distractors | Four optional objects plus a garden dead end |
| Backtracking | Required twice through the foyer |
| Primary role | Separate exact canonical output from current-state legality |

The complete puzzle-wide language contains the cabinet, key, chest, and
treasure interactions, but each becomes legal only after its state and location
prerequisites are met. State-valid decoding therefore removes premature
interactions without removing legal wandering, distractor collection, or other
suboptimal choices. It guarantees legality but not task success.

The flat actions preserve the same semantic content as the parameterized
actions—for example, `use_crowbar_on_cabinet` is paired with `use crowbar on
cabinet`. This avoids changing argument information across representations.

This family is implemented as `moderate_legality_flat` and
`moderate_legality_param`.

## Stress Test Puzzle

The suite should also retain one hard stress-test puzzle.

Name:

```text
hard_planning_flat
```

Optional future name if a parameterized version is added:

```text
hard_planning_param
```

Purpose:

The stress test demonstrates the boundary of hard-constrained decoding. It is expected to expose cases where constrained decoding removes invalid actions but does not solve the underlying planning problem.

Structure:

| Property | Target |
| --- | --- |
| Rooms | 7-9 |
| Optimal path length | 11-14 actions |
| Dependency depth | 3 or more required interactions |
| Branching | Medium-high |
| Distractors | 4 or more |
| Backtracking | Required |
| Expected result | Small models may fail consistently |

The stress test is implemented as `hard_planning_flat`. It should not be the main evidence for success-rate comparisons unless larger models can solve it at nonzero rates.

## Legacy and Pilot Puzzles

The original pilot puzzles are archived under `legacy/puzzles/`. They are preserved for comparison but are no longer part of the active experiment registry.

| Legacy puzzle | Historical role |
| --- | --- |
| `treasure_hunt` | Pilot easy baseline |
| `labyrinth` | Pilot medium branching flat puzzle |
| `labyrinth_param` | Pilot medium branching parameterized puzzle |
| `mansion_param` | Pilot medium backtracking parameterized puzzle |
| `tower` | Pilot hard stress-test puzzle |

The active experiment runner uses the standardized benchmark names only.

## Required Tests

Each final benchmark puzzle must have tests for:

1. Initial state
2. Observation contents
3. Legal actions in representative states
4. Invalid action rejection
5. State immutability and deterministic transitions
6. Full optimal sequence solves the puzzle
7. Optimal sequence length matches the declared difficulty target
8. Distractor actions are legal but non-goal-progressing
9. Locked or gated goal actions are unavailable before prerequisites
10. Solver distance from initial state equals the optimal sequence length
11. Solver policy reaches the goal

For matched flat and parameterized variants, tests must also verify:

1. Both variants have the same room graph.
2. Both variants have the same optimal path length.
3. Both variants have equivalent prerequisite structure.
4. Parameterized variants contain no underscore-style action strings.

## Required Logged Metadata

Experiment logs should include enough metadata to reproduce and interpret results.

At minimum, each log should contain:

1. Puzzle name
2. Puzzle family or benchmark role
3. Action representation
4. Constraint type
5. Model repository or model identifier
6. Model file or quantization where applicable
7. Context length
8. Episode count
9. Maximum step budget
10. Timestamp
11. Puzzle-wide canonical action space
12. Parser version and parser scope
13. Explicit generation/sampling settings
14. Base seed and per-episode seed schedule
15. UTC run identifier shared across all files from one invocation
16. Git commit and dirty status
17. Dependency-lock checksum and exact CLI arguments
18. Resolved model revision and model-file checksum where applicable
19. Content-addressed puzzle snapshot and environment fingerprint

Final logs must be selected through a frozen run manifest listing their exact
relative paths, checksums, intended conditions, and intended comparisons.
Publication-facing exports must consume that manifest rather than scanning the
entire exploratory `logs/` directory. The final logs, run manifest, exported
tables, and export manifest should be committed as thesis artifacts or included
in a versioned data release.

For rented GPU or non-local runs, logs should also record the hardware class and backend when practical.

## Primary Metrics

The main thesis metrics are:

1. Exact canonical action rate
2. Parseable recognized-action rate
3. Non-parseable output rate
4. Illegal action rate among all attempts
5. Legal/applied action rate
6. Task success rate

These correspond directly to the thesis research question.

## Secondary Metrics

The secondary metrics are:

1. Steps to completion
2. Average reward
3. Regret relative to the BFS optimal policy
4. Progress rate
5. Final and best solver distance reached
6. First suboptimal step
7. Recovery after suboptimal attempts
8. Success-conditioned path efficiency
9. Success-weighted efficiency
10. Repeated state-attempt loop rate and repeated-pair step count
11. Within-trajectory attempt entropy
12. Full-attempt trajectory diversity

These metrics support the analysis of decision quality. They should be interpreted as task-grounded behavior measures, not as broad measures of general intelligence.

Path efficiency is undefined for failed episodes; failed episodes contribute
zero only to the explicitly named success-weighted efficiency metric. Loop
metrics operate on every raw attempt and count repeated state-attempt pairs in
non-overlapping intervals, so repeated-step totals cannot exceed the total
number of attempts. Attempt entropy describes diversity within one trajectory
and must not be interpreted as stochastic policy entropy.

## Experimental Use

The recommended experiment sequence is:

1. Run pilot episodes on every final puzzle with the 7B local model.
2. Check for ceiling effects where all agents solve perfectly.
3. Check for floor effects where no agent ever makes meaningful progress.
4. Adjust only puzzle calibration, not the evaluation metrics, if a core puzzle is unusable.
5. Lock the benchmark suite before collecting final thesis results.
6. Run final experiments with a fixed episode count, fixed step budget, fixed model configuration, and fixed prompt.
7. Optionally repeat the same benchmark on a larger rented-GPU model as a model-capability extension.

Every model-backed condition must use the same predefined per-episode seed
schedule. The model sampler is reset before every episode so condition order,
trajectory length in earlier episodes, and puzzle order cannot change the
random stream assigned to a later episode. Sampling parameters must be passed
explicitly and stored in the experiment log.

Before collecting a final run, the intended source must be committed and the
runner should be invoked with `--require-clean`. A single run ID must connect
all files produced by `--puzzle all`. Analysis must use the logged puzzle
snapshot; logs for unknown environments must fail rather than being interpreted
through a fallback puzzle. Filename ordering, directory-wide globbing, and
`export_results.py --all` are exploratory conveniences and must not determine
which results enter final thesis tables.

Exploratory output is grouped as `logs/<UTC-date>/<run-name>_<run-id>/` (or
`logs/<UTC-date>/<run-id>/` without a human label), so separate invocations are
not mixed merely because they were executed on the same day. An explicit
`--output-dir` remains an exact path for frozen artifact runs.

For calibration runs, `run_experiment.py --puzzle` accepts a benchmark-family
name such as `easy_linear` or `medium_branching`. A family selection runs its
matched flat and parameterized renderings together under the same run ID and
manifest; an exact rendering name remains available for faster smoke checks.

The active experiment conditions are:

```text
unconstrained
canonical_choice
state_valid_choice
```

`canonical_choice` uses `Choice(action_space)`: every output is exactly
parseable, but the model may select an action that is illegal in the current
state. `state_valid_choice` uses `Choice(valid_actions)`: every output is both
exactly parseable and currently legal. The prompt and all sampling settings are
identical; only the set admitted by the hard constraint changes.

The core comparison must always be within the same model and puzzle:

```text
same model + same prompt + same puzzle + same step budget
only decoding condition changes
```

## Acceptance Criteria for the Final Suite

The benchmark suite is ready for thesis experiments when:

1. All final puzzles satisfy the `Puzzle` interface.
2. Every final puzzle has passing unit tests.
3. The BFS solver works for every final puzzle.
4. `run_experiment.py --puzzle all` can run the final suite.
5. `analyze.py` can analyze logs from every final puzzle.
6. Each core task family has both flat and parameterized variants.
7. Pilot results show at least one core puzzle that is neither trivial nor impossible for the 7B model.
8. Legacy or pilot puzzles are clearly labeled and do not obscure the thesis-facing benchmark set.
