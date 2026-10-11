"""Log-only representation analysis (no model needed).

Reproduces every number in the thesis's flat-vs-parameterized analysis:

1. rendering equivalence: identical states, observations and valid-action order
2. matched-seed divergence: first step at which same-seed episodes differ
3. behaviour: action-type shares, `look` runs, uptake of goal-critical actions

Usage:
    uv run python -m representation_analysis.log_analysis
Writes artifacts/representation_analysis/log_analysis.json and .md
"""

from __future__ import annotations

import json
from collections import Counter

from environment.solver import solve
from representation_analysis.common import (
    FAMILIES,
    OUTPUT_DIR,
    episodes,
    load_puzzle,
    to_flat,
    translate,
)


def verb(action: str) -> str:
    return action.replace("_", " ").split()[0]


def rendering_equivalence(family: str) -> dict:
    flat, param = load_puzzle(f"{family}_flat"), load_puzzle(f"{family}_param")
    states = solve(flat).state_map
    same_states = set(states) == set(solve(param).state_map)
    obs_diff = order_diff = 0
    for state in states.values():
        if flat.get_observation(state) != param.get_observation(state):
            obs_diff += 1
        mapped = [translate(family, "flat", "param", a) for a in flat.get_valid_actions(state)]
        if mapped != param.get_valid_actions(state):
            order_diff += 1
    return {
        "reachable_states": len(states),
        "same_state_space": same_states,
        "states_with_different_observation": obs_diff,
        "states_with_different_valid_action_order": order_diff,
    }


def divergence(model: str, family: str) -> dict:
    ef, ep = episodes(model, f"{family}_flat"), episodes(model, f"{family}_param")
    first_steps, identical, sites = [], 0, Counter()
    for a, b in zip(ef, ep):
        assert a["episode_seed"] == b["episode_seed"]
        fa = [s["raw_output"] for s in a["steps"]]
        pa = [to_flat(family, "param", s["raw_output"]) for s in b["steps"]]
        k = next((i for i, (x, y) in enumerate(zip(fa, pa)) if x != y), None)
        if k is None and len(fa) == len(pa):
            identical += 1
            continue
        k = min(len(fa), len(pa)) if k is None else k
        first_steps.append(k + 1)
        room = a["steps"][k]["observation"].split(".")[0] if k < len(a["steps"]) else "END"
        sites[f"step {k + 1}, {room}: flat={fa[k] if k < len(fa) else 'END'} / param={pa[k] if k < len(pa) else 'END'}"] += 1
    return {
        "semantically_identical_pairs": identical,
        "first_divergence_steps": sorted(first_steps),
        "most_common_divergence_sites": sites.most_common(5),
    }


def behaviour(model: str, family: str, rendering: str) -> dict:
    eps = episodes(model, f"{family}_{rendering}")
    verbs = Counter(verb(s["raw_output"]) for e in eps for s in e["steps"])
    n = sum(verbs.values())
    max_look_runs = []
    for e in eps:
        run = best = 0
        for s in e["steps"]:
            run = run + 1 if s["raw_output"] == "look" else 0
            best = max(best, run)
        max_look_runs.append(best)
    optimal = load_puzzle(f"{family}_flat").optimal_sequence
    critical = [a for a in dict.fromkeys(optimal) if a != "look" and not a.startswith("move")]
    offered, chosen = Counter(), Counter()
    alternatives: dict[str, Counter] = {a: Counter() for a in critical}
    for e in eps:
        for s in e["steps"]:
            valid = [to_flat(family, rendering, a) for a in s["valid_actions"]]
            choice = to_flat(family, rendering, s["raw_output"])
            for a in critical:
                if a in valid:
                    offered[a] += 1
                    if choice == a:
                        chosen[a] += 1
                    else:
                        alternatives[a][choice] += 1
    return {
        "success": sum(e["success"] for e in eps),
        "attempts": n,
        "action_type_share": {v: verbs[v] / n for v in ("look", "move", "take", "use", "open", "unlock") if verbs[v]},
        "look_share": verbs["look"] / n,
        "max_consecutive_look_per_episode": sorted(max_look_runs),
        "critical_actions_chosen_over_offered": {a: [chosen[a], offered[a]] for a in critical},
        "critical_action_alternatives": {a: dict(alternatives[a].most_common(4)) for a in critical if alternatives[a]},
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {"equivalence": {f: rendering_equivalence(f) for f in FAMILIES}}
    for model in ("7b", "72b"):
        result[model] = {
            f: {
                "divergence": divergence(model, f),
                "flat": behaviour(model, f, "flat"),
                "param": behaviour(model, f, "param"),
            }
            for f in FAMILIES
        }
    result["random"] = {
        f: {r: {"look_share": behaviour("random", f, r)["look_share"]} for r in ("flat", "param")}
        for f in FAMILIES
    }
    (OUTPUT_DIR / "log_analysis.json").write_text(json.dumps(result, indent=2))

    lines = ["# Representation analysis from frozen logs (unconstrained condition)", ""]
    lines += ["## Rendering equivalence", "", "| Family | States | Same state space | Obs. differ | Order differs |", "|---|---|---|---|---|"]
    for f, r in result["equivalence"].items():
        lines.append(f"| {f} | {r['reachable_states']} | {r['same_state_space']} | {r['states_with_different_observation']} | {r['states_with_different_valid_action_order']} |")
    for model in ("7b", "72b"):
        lines += ["", f"## {model.upper()}", "", "| Family | Success F/P | look share F/P | Identical pairs | First divergence steps |", "|---|---|---|---|---|"]
        for f in FAMILIES:
            r = result[model][f]
            lines.append(
                f"| {f} | {r['flat']['success']}/20 vs {r['param']['success']}/20 | "
                f"{r['flat']['look_share']:.1%} vs {r['param']['look_share']:.1%} | "
                f"{r['divergence']['semantically_identical_pairs']}/20 | {r['divergence']['first_divergence_steps']} |"
            )
        lines += ["", "Goal-critical actions, chosen/offered (flat vs param):", ""]
        for f in FAMILIES:
            fl, pa = result[model][f]["flat"], result[model][f]["param"]
            parts = [
                f"{a} {fl['critical_actions_chosen_over_offered'][a][0]}/{fl['critical_actions_chosen_over_offered'][a][1]} vs "
                f"{pa['critical_actions_chosen_over_offered'][a][0]}/{pa['critical_actions_chosen_over_offered'][a][1]}"
                for a in fl["critical_actions_chosen_over_offered"]
            ]
            lines.append(f"- {f}: " + "; ".join(parts))
    (OUTPUT_DIR / "log_analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
