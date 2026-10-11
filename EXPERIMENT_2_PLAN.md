# Experiment 2 — Removing the valid-action list

**Status:** plan, not yet implemented. Written 11 Oct 2026.
**Goal:** complete in about 3 weeks, alongside the review of the tracked changes.

---

## 0. Scope as decided on 11 Oct 2026 (supersedes the run matrix below)

The full matrix in sections 3.4–3.5 was trimmed to keep compute small and run on the laptop:

- **Levels:** L0 and L2 only. L1 was dropped, because L2 already gives both contrasts (format: Unconstrained vs Canonical; legality: Canonical vs State-valid).
- **Renderings:** the five **flat** renderings only. Experiment 1 already covers representation.
- **Stage 1 (7B, laptop, Metal):**
  - L2 on all five flat puzzles: 3 conditions × 5 × 20 = **300 episodes**;
  - L0 on `hard_planning_flat` only: **60 episodes**.

  L0 is unnecessary elsewhere: feedback only appears after a failure, and the 7B never failed outside Hard Planning in Experiment 1. On this laptop, L0 with no failures reproduces Experiment 1 exactly (verified 11 Oct; see section 6).
- **Stage 2 (3B, optional):** L0 and L2 on the five flat puzzles (600 episodes). If it is added after seeing Stage 1, the thesis will say so.
- **Dropped:** L1 and the temperature-0.7 extension.
- **All three decoding conditions are kept.** Any constraint carries information the prompt lacks, Canonical included, and that is the point of the comparison: *constraints help to the extent that they carry information the prompt does not.*

**Run with:** `./run_experiment2_stage1.sh`, which writes to `logs/final_experiment2/` and is copied to `artifacts/` afterwards.

---

## 1. Why this experiment

Experiment 1 found that hard constraints changed almost nothing: the unconstrained models already produced exact, legal actions. That ceiling exists largely because **every prompt listed the currently valid actions**. The professor flagged it as the main weakness, and it is the most likely seminar question.

Experiment 2 removes that information in steps and asks:

> **When the model is *not* told which actions are currently possible, do hard constraints start to matter for compliance, legality and task success?**

Whatever the result, it sharpens the thesis:
- **Constraints help without the list:** the thesis can state *when* constraints matter.
- **They still don't help:** the null result of Experiment 1 becomes much more robust.

---

## 2. What changes, and what stays fixed

**Stays fixed (identical to Experiment 1):**
- the nine puzzle renderings (code frozen, no renaming);
- the three decoding conditions: Unconstrained, Canonical Choice, State-valid Choice;
- the fuzzy parser (`fuzzy_action_parser_v2_global_action_space`), unchanged;
- the episode seed schedule 10000–10019 and the 50-step budget;
- the five-step history of applied actions;
- the sampling settings (temperature 0.2 etc.), backend, and provenance and manifest machinery.

**Changes:**
1. **What the prompt tells the model about actions.** There are three levels (section 3.1).
2. **Environment feedback after a failed attempt.** This is added in *all* Experiment 2 runs (section 3.2).
3. **A second, smaller model:** Qwen2.5-3B-Instruct.

Because Experiment 2 changes two things relative to Experiment 1 (feedback and action information), level **L0** keeps the valid-action list but adds feedback. Comparing Experiment 1 with L0 isolates the effect of feedback. Within Experiment 2, only the action information varies.

---

## 3. Design

### 3.1 Three levels of action information

| Level | The prompt shows | Realistic analogue | What it tests |
|---|---|---|---|
| **L0 — valid list** | Current valid actions (as in Experiment 1) + feedback | Agent shown exactly what is possible now | Feedback alone, compared with Experiment 1 |
| **L1 — vocabulary** | **All** actions that exist in the puzzle (the puzzle-wide canonical space, the same set Canonical Choice enforces), explicitly marked as not all possible at every moment | A tool list that doesn't say which tools apply now | Value of **legality** enforcement |
| **L2 — grammar** | Only the **action format**: verbs and argument patterns, with object names taken from the observation | A tool schema with free arguments | Value of **format and legality** enforcement |

**Interpretation note:** in L1 and L2, **State-valid Choice supplies information the model does not have**. The decoder knows which actions are legal; the model doesn't. The Canonical vs. State-valid contrast then measures the value of *being given legality* through decoding, not only enforcement. The thesis must say this explicitly.

**Grammar generation (L2).** The grammar is derived automatically from each rendering's canonical action space, so it is deterministic and covered by tests. Each action becomes a template by replacing its arguments with placeholders:
- flat example: `look`, `move_<direction>`, `take_<object>`, `open_<object>`, `unlock_<object>`, `use_<object>`, `use_<object>_on_<target>`;
- parameterized example: `look`, `move <direction>`, `take <object>`, `use <object> on <target>`, …

Only the verbs present in that puzzle appear. One generic example uses an object that exists in no puzzle (e.g. `take_lamp` / `take lamp`), so no real action is leaked.

**Object names.** Checked on 11 Oct: in every reachable state, the argument words of every valid action appear literally in the observation. The one exception is Hard Planning, where the text reads "rusty iron key" but the action is `take_rusty_key`. Once carried, the inventory line shows `rusty_key`. This is noted as a known quirk; the frozen puzzle is not edited.

### 3.2 Environment feedback

After each attempt, the next observation gets one extra line:

| Outcome of previous attempt | Feedback line |
|---|---|
| Parse failure | `Your last response was not a recognised action.` |
| Recognised but illegal | `Your last action "<action>" is not possible right now.` |
| Applied | *(no feedback line)* |

- It is added by the **game loop** (environment side), so it applies identically to every condition.
- Only the immediately preceding attempt is reported, never a longer failure history (memory remains future work).
- The raw text of an unparseable response is **not** echoed back, to keep prompts short and avoid feeding the model its own malformed text.
- State-valid Choice never fails, so it never receives feedback. That is a property of the condition, not a difference in treatment.
- **Side effect worth reporting:** a failed attempt now changes the next prompt. This breaks the byte-identical prompt loop that produced the 594 repeated illegal attempts in Experiment 1.

### 3.3 Prompt templates (drafts, frozen after the pilot)

Shared header, unchanged from Experiment 1:
```
You are an agent solving a puzzle. You must find and collect treasure.
Strategy: explore new rooms, pick up items, use items to unlock things.
Avoid repeating the same action. Prioritize unexplored exits and interactions over looking.

Current observation:
{observation}
{feedback_line}
{history_section}
```
Followed by, per level:
- **L0:** `Valid actions: {valid_actions}` + `Choose exactly one action. Respond with ONLY the action name, nothing else.` (identical to Experiment 1)
- **L1:** `Actions that exist in this puzzle (not all of them are possible at every moment): {action_space}` + `Choose exactly one action that is possible now. Respond with ONLY the action name, nothing else.`
- **L2:** `Action format: {grammar}. Use the object names from the observation, written {with underscores | with spaces}.` + `Choose exactly one action that is possible now. Respond with ONLY the action, nothing else.`

New prompt version identifiers are logged: `puzzle_agent_v2_L0`, `…_L1`, `…_L2`, plus `feedback_v1`.

### 3.4 Models, sampling, and run matrix

- **7B:** Qwen2.5-7B-Instruct Q4_K_M, the same pinned GGUF as Experiment 1 (already downloaded and SHA-verified).
- **3B:** Qwen2.5-3B-Instruct Q4_K_M from `bartowski/Qwen2.5-3B-Instruct-GGUF`, about 2 GB. The revision and SHA-256 are pinned at download time. *Needs your OK to download.*
- **1B is not used:** probably at the floor everywhere, which would be uninformative.
- **Temperature 0.2** for all core runs.

| Priority | Model | Levels | Conditions × renderings × episodes |
|---|---|---|---|
| **Core** | 7B | L0, L1, L2 | 3 × 9 × 20 = 540 episodes per level |
| **Core** | 3B | L0, L1, L2 | 540 episodes per level |
| Extension | 7B | L2 at temperature 0.7 | 540 episodes |
| Not rerun | Random baseline | none | Unaffected by prompts; Experiment 1 results reused |

### 3.5 Compute estimate

- Experiment 1's full 7B run took at most about 10 hours on the M4 (run start to export).
- Without the list, more episodes will hit the 50-step cap, so assume **about 12–15 hours per 7B level** and **about 5–8 hours per 3B level**.
- Core total: roughly **55–70 hours of laptop compute**, about 4–5 overnight-plus-day runs.
- **Fallback:** a rented GPU (as for the 72B) would cut this to a few hours. It would change the backend for those runs, so it would have to be reported, and all levels of one model should run on the same hardware.

---

## 4. Hypotheses (fixed before running)

| # | Hypothesis | Comparison |
|---|---|---|
| H1 | Without the list, the compliance ceiling disappears: Unconstrained shows parse failures at L2 and illegal attempts at L1 and L2, more for 3B than 7B | Unconstrained rates, L0 vs L1 vs L2 |
| H2 | At L1 and L2, State-valid Choice achieves higher success than Unconstrained and Canonical Choice | Paired success by seed |
| H3 | Canonical Choice improves on Unconstrained mainly at L2 (where format errors occur), little at L1 | Paired Unconstrained vs Canonical |
| H4 | State-valid success at L1/L2 approaches its L0 level, because decoding supplies the missing legality information | State-valid across levels |
| H5 | Feedback alone (Experiment 1 → L0, 7B) reduces repeated illegal attempts in hard_planning_flat | Experiment 1 vs L0 |

All outcomes, including those that contradict these, are reported.

---

## 5. Measures and analysis

**Primary**, per model × level × rendering × condition, with raw counts:
- parse-failure rate;
- illegal-attempt rate;
- success, with 95% Wilson intervals.

**Paired contrasts:**
- **Per cell:** count discordant seed pairs (e.g. State-valid succeeds where Canonical fails, and vice versa) and run an exact McNemar test.
- **Across renderings:** an exact sign test on the pooled discordant pairs. Matched flat and parameterized renderings are not independent, so also report the result for the **five flat renderings only** as a robustness check.
- Steps are never treated as independent observations.

**Secondary** (existing scripts, unchanged definitions):
- steps to success, progress rate, final and best distance, repetition rates, trajectory diversity.

**New descriptive measures:**
- **Parse-failure taxonomy** (unconstrained only), classified from logged raw outputs:
  - separator mismatch (`take rusty key` in a flat puzzle);
  - wrong or invented object name;
  - unknown verb;
  - extra text around a valid action;
  - empty output.
- **Response to feedback:** probability that the attempt after a failure repeats the failed action.
- **Constraint activity:** share of steps at which the constrained conditions' trajectories diverge from Unconstrained (same method as Experiment 1).

**Headline figure:** success by information level (L0 → L1 → L2), one line per decoding condition, one panel per model, with the random baseline as a reference line.

---

## 6. Implementation plan

All changes are **additive**. Experiment 1 behaviour stays the default and is proven unchanged by tests.

| File | Change |
|---|---|
| `agents/prompting.py` (new) | Prompt variants L0/L1/L2, the feedback line, and version IDs. Experiment 1's `PROMPT_TEMPLATE` stays untouched in `agents/unconstrained.py`. |
| `environment/action_language.py` (new) | Deterministic grammar generation from a rendering's action space (flat and parameterized). |
| `agents/unconstrained.py`, `agents/constrained.py` | Optional `prompt_variant` argument, defaulting to Experiment 1 behaviour. Agents receive the action space (already passed) for L1/L2. |
| `agents/game_loop.py` | Optional `env_feedback=False` argument. When on, the feedback line is appended to the next observation, and each step logs the feedback actually shown. |
| `run_experiment.py` | New flags `--prompt-variant {exp1,L0,L1,L2}` and `--env-feedback`. Both are recorded in logs and manifests. |
| `config.py` | Nothing new; the 3B model is selected via the existing `MODEL_REPO` / `MODEL_FILE` / `MODEL_REVISION` environment variables. |
| `analysis_exp2/` (new) | Parse-failure taxonomy, feedback response, paired tests, Experiment 1 ↔ 2 tables, figures. Reuses `analyze.py` metrics. |
| `tests/` | New tests (below). |

**Tests that must pass before any real run:**
1. With default settings, every rendered prompt is **byte-identical** to Experiment 1 (checked against the prompts stored in the frozen logs).
2. **Exact-replay regression:** two logged Experiment 1 episodes regenerate all 100 actions exactly after the changes (the check used on 8 Oct).
3. Grammar generation: one template per verb pattern; no real object names leaked; flat vs parameterized separators correct.
4. Feedback appears only after failures, with the correct wording; State-valid never receives it.
5. L1's listed vocabulary equals Canonical Choice's admitted set.
6. The existing 334 tests still pass, with `testpaths = ["tests"]` added to `pyproject.toml`.

---

## 7. Procedure

1. **Implement and test** (section 6).
2. **Pilot:** 7B and 3B, levels L1 and L2, two renderings (`easy_linear_flat`, `moderate_legality_param`), 3 episodes each. The pilot only checks prompt rendering, the parser and timing. **Pilot data is never used in the results.** Prompt wording may be adjusted only at this stage.
3. **Freeze:** commit, tag `thesis-experiments-v2`, clean working tree (the runner already enforces this for final runs).
4. **Run** the core matrix into `artifacts/final_experiment2/<model>_<level>/`, each with its own run manifest.
5. **Export** through the manifests (existing `export_results.py`), then run `analysis_exp2/`.
6. **Extension** run (7B, L2, temperature 0.7) only if the core runs finish on schedule.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Floor effect: everything fails at L2, especially with the 3B | Still informative for compliance (H1). The pilot gives early warning. L1 provides an intermediate level. |
| Too much freedom in prompt wording ("prompt hacking") | Wording is frozen after the pilot and documented. Pilot data is excluded. |
| Code changes accidentally alter Experiment 1 behaviour | Byte-identical prompt tests plus the exact-replay regression test. |
| Feedback confounds the Experiment 1 → 2 comparison | L0 isolates feedback; within Experiment 2, only the information level varies. |
| Runtime overruns | Priority order: 7B core, then 3B core, then the extension. Rented GPU as fallback, reported. |
| The Hard Planning "rusty iron key" naming quirk | Reported as a known property; the frozen puzzle is not changed. |

---

## 9. Where it goes in the thesis

**Methods:** a new subsection, *3.6 Experiment 2: reduced action information*. It covers levels L0–L2, feedback, the 3B model, the run matrix and the hypotheses. Most of it can come straight from this plan.

**Results:** a new part, *4.10 Experiment 2*, mirroring 4.2–4.4:
- compliance and legality by level;
- success by level and condition (the headline figure);
- paired contrasts;
- the parse-failure taxonomy;
- the effect of feedback.

**Discussion and conclusion:**
- the research-question answer becomes **two-regime**: with versus without the action list;
- update the compliance-ceiling discussion and the implications for practice;
- remove the corresponding item from future work;
- update the abstract.

---

## 10. Timeline

| Week | Work |
|---|---|
| 1 | Implementation and tests (2–3 days); 3B download; pilot; freeze and tag; start the 7B runs |
| 2 | Remaining runs (overnight); exports; analysis scripts; figures |
| 3 | Write 3.6 and 4.10; update Discussion, Conclusion and abstract |
| Throughout | Review the tracked changes in the Word file; write the representation and masking sections |

---

## 11. Decisions needed from you

1. **OK to download Qwen2.5-3B-Instruct Q4_K_M** (`bartowski/Qwen2.5-3B-Instruct-GGUF`, about 2 GB)?
2. **Feedback wording** in section 3.2: fine as drafted?
3. **The temperature-0.7 extension:** include it if time allows, or drop it?
4. **Compute:** laptop only (consistent with Experiment 1's 7B), or a rented GPU if runs take too long?
