# Experiment 2 analysis (Qwen2.5-7B)

Levels present: Valid-action list (Exp. 1), L0: valid-action list + feedback, L1: all puzzle actions + feedback

L0 was run on hard_planning_flat only; elsewhere L0 is identical to Exp. 1 (no failures, so no feedback is ever shown; verified by exact replay).

## Success (episodes out of 20, 95% Wilson interval)

| Level | Puzzle | Unconstrained | Canonical | State-valid |
|---|---|---|---|---|
| exp1 | easy_linear_flat | 20/20 [84%, 100%] | 20/20 [84%, 100%] | 20/20 [84%, 100%] |
| exp1 | medium_branching_flat | 20/20 [84%, 100%] | 20/20 [84%, 100%] | 20/20 [84%, 100%] |
| exp1 | medium_backtracking_flat | 5/20 [11%, 47%] | 5/20 [11%, 47%] | 5/20 [11%, 47%] |
| exp1 | moderate_legality_flat | 17/20 [64%, 95%] | 17/20 [64%, 95%] | 17/20 [64%, 95%] |
| exp1 | hard_planning_flat | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] |
| L0 | hard_planning_flat | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] |
| L1 | easy_linear_flat | 20/20 [84%, 100%] | 20/20 [84%, 100%] | 20/20 [84%, 100%] |
| L1 | medium_branching_flat | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] |
| L1 | medium_backtracking_flat | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] |
| L1 | moderate_legality_flat | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] |
| L1 | hard_planning_flat | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] | 0/20 [-0%, 16%] |

## Output compliance (share of attempts)

| Level | Puzzle | Parse fail Unc | Illegal Unc | Illegal Canon | Illegal SV | Unc = Canon trajectories |
|---|---|---|---|---|---|---|
| exp1 | easy_linear_flat | 0/240 (0.0%) | 0.0% | 0.0% | 0.0% | 20/20 |
| exp1 | medium_branching_flat | 0/351 (0.0%) | 0.0% | 0.0% | 0.0% | 20/20 |
| exp1 | medium_backtracking_flat | 0/860 (0.0%) | 0.0% | 0.0% | 0.0% | 20/20 |
| exp1 | moderate_legality_flat | 0/667 (0.0%) | 0.0% | 0.0% | 0.0% | 20/20 |
| exp1 | hard_planning_flat | 0/1000 (0.0%) | 59.4% | 59.4% | 0.0% | 20/20 |
| L0 | hard_planning_flat | 0/1000 (0.0%) | 2.0% | 2.0% | 0.0% | 20/20 |
| L1 | easy_linear_flat | 0/565 (0.0%) | 22.1% | 22.1% | 0.0% | 20/20 |
| L1 | medium_branching_flat | 0/1000 (0.0%) | 3.7% | 3.7% | 0.0% | 20/20 |
| L1 | medium_backtracking_flat | 61/1000 (6.1%) | 33.0% | 38.3% | 0.0% | 14/20 |
| L1 | moderate_legality_flat | 0/1000 (0.0%) | 14.0% | 14.0% | 0.0% | 20/20 |
| L1 | hard_planning_flat | 0/1000 (0.0%) | 40.1% | 40.1% | 0.0% | 20/20 |

## Paired success contrasts (discordant seed pairs; exact sign test)

| Level | Contrast | Pooled over puzzles | p |
|---|---|---|---|
| exp1 | unc_vs_canon | Unc_only 0, Canon_only 0 (5 puzzles) | — |
| exp1 | canon_vs_sv | Canon_only 0, SV_only 0 (5 puzzles) | — |
| L0 | unc_vs_canon | Unc_only 0, Canon_only 0 (1 puzzles) | — |
| L0 | canon_vs_sv | Canon_only 0, SV_only 0 (1 puzzles) | — |
| L1 | unc_vs_canon | Unc_only 0, Canon_only 0 (5 puzzles) | — |
| L1 | canon_vs_sv | Canon_only 0, SV_only 0 (5 puzzles) | — |

## Goal-critical interactions: times chosen / times valid

- **exp1 easy_linear_flat** — `take_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `unlock_chest`: Unc 20/20 / Canon 20/20 / SV 20/20; `open_chest`: Unc 20/59 / Canon 20/59 / SV 20/59; `take_treasure`: Unc 20/20 / Canon 20/20 / SV 20/20
- **exp1 medium_branching_flat** — `take_scroll`: Unc 20/21 / Canon 20/21 / SV 20/21; `use_scroll`: Unc 20/32 / Canon 20/32 / SV 20/32; `open_pedestal`: Unc 20/32 / Canon 20/32 / SV 20/32; `take_gem`: Unc 20/20 / Canon 20/20 / SV 20/20
- **exp1 medium_backtracking_flat** — `take_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `use_key`: Unc 5/160 / Canon 5/160 / SV 5/160; `open_case`: Unc 5/10 / Canon 5/10 / SV 5/10; `take_diamond`: Unc 5/5 / Canon 5/5 / SV 5/5
- **exp1 moderate_legality_flat** — `take_crowbar`: Unc 20/20 / Canon 20/20 / SV 20/20; `use_crowbar_on_cabinet`: Unc 20/20 / Canon 20/20 / SV 20/20; `take_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `use_key_on_chest`: Unc 18/43 / Canon 18/43 / SV 18/43; `open_chest`: Unc 18/36 / Canon 18/36 / SV 18/36; `take_treasure`: Unc 17/17 / Canon 17/17 / SV 17/17
- **exp1 hard_planning_flat** — `take_rusty_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `unlock_cellar`: Unc 0/733 / Canon 0/733 / SV 0/202; `take_silver_key`: Unc 0/0 / Canon 0/0 / SV 0/0; `unlock_throne_room`: Unc 0/0 / Canon 0/0 / SV 0/0; `take_crown`: Unc 0/0 / Canon 0/0 / SV 0/0
- **L0 hard_planning_flat** — `take_rusty_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `unlock_cellar`: Unc 0/194 / Canon 0/194 / SV 0/202; `take_silver_key`: Unc 0/0 / Canon 0/0 / SV 0/0; `unlock_throne_room`: Unc 0/0 / Canon 0/0 / SV 0/0; `take_crown`: Unc 0/0 / Canon 0/0 / SV 0/0
- **L1 easy_linear_flat** — `take_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `unlock_chest`: Unc 20/40 / Canon 20/40 / SV 20/43; `open_chest`: Unc 20/160 / Canon 20/160 / SV 20/60; `take_treasure`: Unc 20/48 / Canon 20/48 / SV 20/39
- **L1 medium_branching_flat** — `take_scroll`: Unc 20/20 / Canon 20/20 / SV 20/20; `use_scroll`: Unc 0/327 / Canon 0/327 / SV 0/257; `open_pedestal`: Unc 0/0 / Canon 0/0 / SV 0/0; `take_gem`: Unc 0/0 / Canon 0/0 / SV 0/0
- **L1 medium_backtracking_flat** — `take_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `use_key`: Unc 0/225 / Canon 0/226 / SV 0/176; `open_case`: Unc 0/0 / Canon 0/0 / SV 0/0; `take_diamond`: Unc 0/0 / Canon 0/0 / SV 0/0
- **L1 moderate_legality_flat** — `take_crowbar`: Unc 20/40 / Canon 20/40 / SV 20/43; `use_crowbar_on_cabinet`: Unc 20/20 / Canon 20/20 / SV 20/20; `take_key`: Unc 20/23 / Canon 20/23 / SV 20/23; `use_key_on_chest`: Unc 0/298 / Canon 0/298 / SV 0/325; `open_chest`: Unc 0/0 / Canon 0/0 / SV 0/0; `take_treasure`: Unc 0/0 / Canon 0/0 / SV 0/0
- **L1 hard_planning_flat** — `take_rusty_key`: Unc 20/20 / Canon 20/20 / SV 20/20; `unlock_cellar`: Unc 0/661 / Canon 0/661 / SV 0/460; `take_silver_key`: Unc 0/0 / Canon 0/0 / SV 0/0; `unlock_throne_room`: Unc 0/0 / Canon 0/0 / SV 0/0; `take_crown`: Unc 0/0 / Canon 0/0 / SV 0/0

## Progress (solver distance to goal)

| Level | Puzzle | Start | Best (Unc/Canon/SV) | Final (Unc/Canon/SV) |
|---|---|---|---|---|
| exp1 | easy_linear_flat | 6 | 0.0/0.0/0.0 | 0.0/0.0/0.0 |
| exp1 | medium_branching_flat | 7 | 0.0/0.0/0.0 | 0.0/0.0/0.0 |
| exp1 | medium_backtracking_flat | 8 | 3.0/3.0/3.0 | 3.9/3.9/3.9 |
| exp1 | moderate_legality_flat | 10 | 0.3/0.3/0.3 | 0.5/0.5/0.5 |
| exp1 | hard_planning_flat | 11 | 9.0/9.0/9.0 | 9.2/9.2/10.8 |
| L0 | hard_planning_flat | 11 | 9.0/9.0/9.0 | 10.6/10.6/10.8 |
| L1 | easy_linear_flat | 6 | 0.0/0.0/0.0 | 0.0/0.0/0.0 |
| L1 | medium_branching_flat | 7 | 3.0/3.0/3.0 | 3.1/3.1/3.5 |
| L1 | medium_backtracking_flat | 8 | 4.0/4.0/4.0 | 5.3/5.3/5.5 |
| L1 | moderate_legality_flat | 10 | 3.0/3.0/3.0 | 3.6/3.6/3.5 |
| L1 | hard_planning_flat | 11 | 9.0/9.0/9.0 | 9.2/9.2/9.0 |

## Repetition after a failed attempt (next output identical / failures)

- exp1 hard_planning_flat: Unc 574/578, Canon 574/578
- L0 hard_planning_flat: Unc 0/20, Canon 0/20
- L1 easy_linear_flat: Unc 0/125, Canon 0/125
- L1 medium_branching_flat: Unc 0/36, Canon 0/36
- L1 medium_backtracking_flat: Unc 49/383, Canon 160/375
- L1 moderate_legality_flat: Unc 0/139, Canon 0/139
- L1 hard_planning_flat: Unc 0/389, Canon 0/389

## Parse-failure kinds (unconstrained)

- L1 medium_backtracking_flat: {'valid_verb_unknown_object': 61}
