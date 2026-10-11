# 7B action-probability analysis

## Validation (top-scored action vs logged choice)

| Rendering | Logged steps | Top = logged | Mean P(logged) |
|---|---|---|---|
| easy_linear_flat | 240 | 98.8% | 0.88 |
| easy_linear_param | 219 | 98.6% | 0.89 |
| medium_backtracking_flat | 860 | 97.3% | 0.85 |
| medium_backtracking_param | 1000 | 95.9% | 0.85 |
| medium_branching_flat | 351 | 95.7% | 0.80 |
| medium_branching_param | 733 | 96.0% | 0.80 |
| moderate_legality_flat | 667 | 93.3% | 0.81 |
| moderate_legality_param | 980 | 97.4% | 0.86 |

## Matched pairs: probability mass by action type (flat → param)

| Family | Type | Pairs | Mean flat | Mean param | Visit-weighted flat | Visit-weighted param | Pairs where param higher |
|---|---|---|---|---|---|---|---|
| easy_linear | look | 37 | 0.134 | 0.238 | 0.161 | 0.307 | 92% |
| easy_linear | move | 37 | 0.419 | 0.384 | 0.464 | 0.368 | 46% |
| easy_linear | take | 7 | 0.983 | 0.967 | 0.986 | 0.976 | 29% |
| easy_linear | interact | 14 | 0.688 | 0.514 | 0.657 | 0.498 | 21% |
| medium_branching | look | 112 | 0.312 | 0.480 | 0.325 | 0.495 | 82% |
| medium_branching | move | 112 | 0.406 | 0.282 | 0.436 | 0.347 | 32% |
| medium_branching | take | 23 | 0.665 | 0.626 | 0.450 | 0.390 | 26% |
| medium_branching | interact | 37 | 0.439 | 0.332 | 0.439 | 0.237 | 38% |
| medium_backtracking | look | 153 | 0.428 | 0.555 | 0.553 | 0.612 | 77% |
| medium_backtracking | move | 153 | 0.433 | 0.305 | 0.376 | 0.315 | 31% |
| medium_backtracking | take | 25 | 0.539 | 0.526 | 0.482 | 0.464 | 36% |
| medium_backtracking | interact | 30 | 0.262 | 0.273 | 0.148 | 0.189 | 60% |
| moderate_legality | look | 278 | 0.402 | 0.505 | 0.452 | 0.549 | 72% |
| moderate_legality | move | 278 | 0.384 | 0.314 | 0.410 | 0.329 | 41% |
| moderate_legality | take | 78 | 0.556 | 0.450 | 0.550 | 0.467 | 13% |
| moderate_legality | interact | 30 | 0.543 | 0.510 | 0.562 | 0.556 | 43% |

## P(look): list spelling x history spelling (mean over matched states with history)

| Family | n | list flat, hist flat | list flat, hist param | list param, hist flat | list param, hist param |
|---|---|---|---|---|---|
| easy_linear | 36 | 0.138 | 0.124 | 0.251 | 0.245 |
| all | 576 | 0.375 | 0.411 | 0.568 | 0.496 |
| medium_branching | 111 | 0.308 | 0.258 | 0.517 | 0.476 |
| medium_backtracking | 152 | 0.430 | 0.475 | 0.696 | 0.554 |
| moderate_legality | 277 | 0.402 | 0.475 | 0.560 | 0.506 |

## Goal-critical actions at matched prompts

| Action (flat / param) | Pairs | Mean P flat | Mean P param | Pairs where param higher |
|---|---|---|---|---|
| easy_linear: take_key | take key | 1 | 0.990 | 0.990 | 100% |
| easy_linear: unlock_chest | use key on chest | 3 | 0.909 | 0.972 | 100% |
| easy_linear: open_chest | open chest | 11 | 0.627 | 0.390 | 0% |
| easy_linear: take_treasure | take treasure | 6 | 0.981 | 0.964 | 17% |
| medium_branching: take_scroll | take scroll | 3 | 0.520 | 0.392 | 0% |
| medium_branching: use_scroll | use scroll on gate | 8 | 0.470 | 0.881 | 100% |
| medium_branching: open_pedestal | open pedestal | 29 | 0.430 | 0.181 | 21% |
| medium_branching: take_gem | take gem | 8 | 0.982 | 0.970 | 25% |
| medium_backtracking: take_key | take key | 1 | 0.988 | 0.991 | 100% |
| medium_backtracking: use_key | use key on door | 22 | 0.215 | 0.324 | 77% |
| medium_backtracking: open_case | open case | 8 | 0.389 | 0.132 | 12% |
| medium_backtracking: take_diamond | take diamond | 3 | 0.998 | 0.998 | 33% |
| moderate_legality: take_crowbar | take crowbar | 13 | 0.733 | 0.664 | 23% |
| moderate_legality: use_crowbar_on_cabinet | use crowbar on cabinet | 6 | 0.998 | 0.993 | 0% |
| moderate_legality: take_key | take key | 5 | 0.973 | 0.868 | 0% |
| moderate_legality: use_key_on_chest | use key on chest | 10 | 0.476 | 0.634 | 100% |
| moderate_legality: open_chest | open chest | 14 | 0.395 | 0.215 | 21% |
| moderate_legality: take_treasure | take treasure | 6 | 0.992 | 0.974 | 0% |

## Where the log-probability differs (mean over matched pairs, nats)

| Family/type | first token flat | first token param | continuation+end flat | continuation+end param | end only flat | end only param |
|---|---|---|---|---|---|---|
| easy_linear/interact | -0.55 | -1.60 | -0.00 | -0.00 | -0.00 | -0.00 |
| easy_linear/look | -5.70 | -3.34 | -0.00 | -0.00 | -0.00 | -0.00 |
| easy_linear/move | -2.16 | -2.23 | -1.27 | -2.25 | -0.00 | -0.00 |
| easy_linear/take | -0.02 | -0.03 | -0.00 | -0.00 | -0.00 | -0.00 |
| medium_backtracking/interact | -1.64 | -1.77 | -0.00 | -0.00 | -0.00 | -0.00 |
| medium_backtracking/look | -2.25 | -1.40 | -0.00 | -0.00 | -0.00 | -0.00 |
| medium_backtracking/move | -1.80 | -2.24 | -3.05 | -3.99 | -0.00 | -0.00 |
| medium_backtracking/take | -1.84 | -1.88 | -0.00 | -0.00 | -0.00 | -0.00 |
| medium_branching/interact | -1.29 | -1.91 | -0.01 | -0.00 | -0.00 | -0.00 |
| medium_branching/look | -3.24 | -1.87 | -0.00 | -0.01 | -0.00 | -0.01 |
| medium_branching/move | -2.09 | -2.36 | -1.82 | -3.36 | -0.00 | -0.00 |
| medium_branching/take | -1.18 | -1.62 | -0.00 | -0.00 | -0.00 | -0.00 |
| moderate_legality/interact | -1.08 | -1.29 | -0.00 | -0.00 | -0.00 | -0.00 |
| moderate_legality/look | -2.46 | -1.48 | -0.00 | -0.00 | -0.00 | -0.00 |
| moderate_legality/move | -2.33 | -2.20 | -1.96 | -3.94 | -0.00 | -0.00 |
| moderate_legality/take | -1.22 | -1.86 | -2.05 | -2.12 | -0.00 | -0.00 |

## Tokenisation

- `look` → ['look']
- `move_east` → ['move', '_e', 'ast']
- `move_north` → ['move', '_n', 'orth']
- `move_south` → ['move', '_s', 'outh']
- `move_west` → ['move', '_w', 'est']
- `open_chest` → ['open', '_ch', 'est']
- `take_key` → ['take', '_key']
- `take_treasure` → ['take', '_t', 're', 'asure']
- `unlock_chest` → ['unlock', '_ch', 'est']
- `move east` → ['move', ' east']
- `move north` → ['move', ' north']
- `move south` → ['move', ' south']
- `move west` → ['move', ' west']
- `open chest` → ['open', ' chest']
- `take key` → ['take', ' key']
- `take treasure` → ['take', ' treasure']
- `use key on chest` → ['use', ' key', ' on', ' chest']
- `open_case` → ['open', '_case']
- `take_candle` → ['take', '_c', 'andle']
- `take_coin` → ['take', '_coin']
- `take_diamond` → ['take', '_d', 'iamond']
- `take_letter` → ['take', '_letter']
- `take_map` → ['take', '_map']
- `use_key` → ['use', '_key']
- `open case` → ['open', ' case']
- `take candle` → ['take', ' candle']
- `take coin` → ['take', ' coin']
- `take diamond` → ['take', ' diamond']
- `take letter` → ['take', ' letter']
- `take map` → ['take', ' map']
- `use key on door` → ['use', ' key', ' on', ' door']
- `open_pedestal` → ['open', '_ped', 'est', 'al']
- `take_gem` → ['take', '_gem']
- `take_scroll` → ['take', '_scroll']
- `take_sword` → ['take', '_s', 'word']
- `take_torch` → ['take', '_t', 'orch']
- `use_scroll` → ['use', '_scroll']
- `open pedestal` → ['open', ' pedestal']
- `take gem` → ['take', ' gem']
- `take scroll` → ['take', ' scroll']
- `take sword` → ['take', ' sword']
- `take torch` → ['take', ' torch']
- `use scroll on gate` → ['use', ' scroll', ' on', ' gate']
- `take_book` → ['take', '_book']
- `take_crowbar` → ['take', '_c', 'row', 'bar']
- `take_hammer` → ['take', '_h', 'ammer']
- `use_crowbar_on_cabinet` → ['use', '_c', 'row', 'bar', '_on', '_c', 'abinet']
- `use_key_on_chest` → ['use', '_key', '_on', '_ch', 'est']
- `take book` → ['take', ' book']
- `take crowbar` → ['take', ' crow', 'bar']
- `take hammer` → ['take', ' hammer']
- `use crowbar on cabinet` → ['use', ' crow', 'bar', ' on', ' cabinet']

## Hard Planning (7B), Great Hall with key: mean probabilities over prompts

- whole_string_over_valid: move_west 0.393, move_south 0.294, look 0.190, move_north 0.113, unlock_cellar 0.010
- masked_state_valid_T1: move_west 0.393, move_south 0.307, look 0.169, move_north 0.122, unlock_cellar 0.009
- masked_state_valid_T0.2: move_west 0.421, move_south 0.382, move_north 0.117, look 0.080, unlock_cellar 0.000
- whole_string_over_canonical: move_east 0.036
