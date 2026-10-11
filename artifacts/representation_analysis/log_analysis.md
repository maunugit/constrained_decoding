# Representation analysis from frozen logs (unconstrained condition)

## Rendering equivalence

| Family | States | Same state space | Obs. differ | Order differs |
|---|---|---|---|---|
| easy_linear | 15 | True | 0 | 0 |
| medium_branching | 200 | True | 0 | 0 |
| medium_backtracking | 448 | True | 0 | 0 |
| moderate_legality | 508 | True | 0 | 0 |

## 7B

| Family | Success F/P | look share F/P | Identical pairs | First divergence steps |
|---|---|---|---|---|
| easy_linear | 20/20 vs 20/20 | 15.8% vs 26.9% | 0/20 | [2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3] |
| medium_branching | 20/20 vs 8/20 | 30.8% vs 53.3% | 0/20 | [2, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 9, 9] |
| medium_backtracking | 5/20 vs 0/20 | 46.3% vs 66.9% | 0/20 | [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] |
| moderate_legality | 17/20 vs 1/20 | 37.6% vs 58.3% | 0/20 | [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2] |

Goal-critical actions, chosen/offered (flat vs param):

- easy_linear: take_key 20/20 vs 20/20; unlock_chest 20/20 vs 20/20; open_chest 20/59 vs 20/43; take_treasure 20/20 vs 20/20
- medium_branching: take_scroll 20/21 vs 20/20; use_scroll 20/32 vs 20/20; open_pedestal 20/32 vs 9/289; take_gem 20/20 vs 8/8
- medium_backtracking: take_key 20/20 vs 0/0; use_key 5/160 vs 0/0; open_case 5/10 vs 0/0; take_diamond 5/5 vs 0/0
- moderate_legality: take_crowbar 20/20 vs 20/37; use_crowbar_on_cabinet 20/20 vs 1/1; take_key 20/20 vs 1/1; use_key_on_chest 18/43 vs 1/1; open_chest 18/36 vs 1/3; take_treasure 17/17 vs 1/1

## 72B

| Family | Success F/P | look share F/P | Identical pairs | First divergence steps |
|---|---|---|---|---|
| easy_linear | 20/20 vs 20/20 | 0.0% vs 0.0% | 0/20 | [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5] |
| medium_branching | 14/20 vs 18/20 | 0.0% vs 0.0% | 0/20 | [1, 1, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7] |
| medium_backtracking | 0/20 vs 0/20 | 0.0% vs 0.0% | 4/20 | [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8, 8, 8, 8, 8] |
| moderate_legality | 20/20 vs 20/20 | 0.0% vs 0.0% | 13/20 | [3, 6, 8, 9, 9, 9, 14] |

Goal-critical actions, chosen/offered (flat vs param):

- easy_linear: take_key 20/20 vs 20/20; unlock_chest 20/20 vs 20/20; open_chest 20/20 vs 20/40; take_treasure 20/20 vs 20/20
- medium_branching: take_scroll 20/38 vs 18/60; use_scroll 14/196 vs 18/18; open_pedestal 14/14 vs 18/18; take_gem 14/14 vs 18/18
- medium_backtracking: take_key 0/0 vs 0/0; use_key 0/0 vs 0/0; open_case 0/0 vs 0/0; take_diamond 0/0 vs 0/0
- moderate_legality: take_crowbar 20/43 vs 20/40; use_crowbar_on_cabinet 20/20 vs 20/20; take_key 20/20 vs 20/20; use_key_on_chest 20/20 vs 20/20; open_chest 20/22 vs 20/20; take_treasure 20/20 vs 20/20
