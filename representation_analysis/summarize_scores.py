"""Summarise the 7B action scores produced by score_action_probs.py.

Usage:
    uv run python -m representation_analysis.summarize_scores
Writes artifacts/representation_analysis/score_summary.json and .md
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict

from representation_analysis.common import FAMILIES, OUTPUT_DIR, load_puzzle, to_flat


def load(name: str) -> list[dict]:
    path = OUTPUT_DIR / f"scores_{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalised(rec: dict, actions: list[str]) -> dict[str, float]:
    """Whole-string probabilities renormalised over ``actions``."""
    lps = {a: rec["scores"][a]["logprob"] for a in actions}
    m = max(lps.values())
    z = sum(math.exp(v - m) for v in lps.values())
    return {a: math.exp(v - m) / z for a, v in lps.items()}


def category(action: str) -> str:
    v = action.replace("_", " ").split()[0]
    return v if v in ("look", "move", "take") else "interact"


def critical_actions(family: str) -> list[str]:
    opt = load_puzzle(f"{family}_flat").optimal_sequence
    return [a for a in dict.fromkeys(opt) if a != "look" and not a.startswith("move")]


def describe(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
    }


def main() -> None:
    rep = load("representation")
    hp = load("hard_planning")
    summary: dict = {}

    # --- 1. Validation: does the model's top-scored action match the logged choice?
    val = defaultdict(lambda: [0, 0, 0.0])
    for r in rep:
        if not r["logged_count"]:
            continue
        p = normalised(r, r["valid_actions"])
        top = max(p, key=p.get)
        key = (r["family"], r["rendering"])
        val[key][0] += r["logged_choices"].get(top, 0)
        val[key][1] += r["logged_count"]
        val[key][2] += sum(p.get(c, 0.0) * n for c, n in r["logged_choices"].items())
    summary["validation"] = {
        f"{f}_{rd}": {
            "logged_steps": n,
            "top_scored_equals_logged_choice": hit / n,
            "mean_normalised_prob_of_logged_choice": s / n,
        }
        for (f, rd), (hit, n, s) in sorted(val.items())
    }

    # --- 2. Matched pairs: same state + history, only the action spelling differs.
    pairs = defaultdict(dict)
    for r in rep:
        pairs[r["pair_key"]][r["rendering"]] = r
    cat_shift = defaultdict(lambda: defaultdict(list))  # family -> category -> [(flat, param, weight)]
    crit = defaultdict(list)
    decomposition = defaultdict(lambda: defaultdict(list))
    for key, both in pairs.items():
        if len(both) != 2:
            continue
        f, p = both["flat"], both["param"]
        fam = f["family"]
        weight = f["logged_count"] + p["logged_count"]
        pf, pp = normalised(f, f["valid_actions"]), normalised(p, p["valid_actions"])
        flat_of = {a: to_flat(fam, "param", a) for a in p["valid_actions"]}
        mass_f, mass_p = defaultdict(float), defaultdict(float)
        for a, v in pf.items():
            mass_f[category(a)] += v
        for a, v in pp.items():
            mass_p[category(flat_of[a])] += v
        for c in ("look", "move", "take", "interact"):
            if any(category(a) == c for a in f["valid_actions"]):
                cat_shift[fam][c].append((mass_f[c], mass_p[c], weight))
        for a in critical_actions(fam):
            if a in pf:
                pa = next(x for x in p["valid_actions"] if flat_of[x] == a)
                crit[(fam, a, pa)].append((pf[a], pp[pa], weight))
        # Where is probability gained or lost? first token vs continuation+end.
        for pa in p["valid_actions"]:
            fa = flat_of[pa]
            sf, sp = f["scores"][fa], p["scores"][pa]
            for which, s in (("flat", sf), ("param", sp)):
                decomposition[(fam, category(fa))][which + "_first"].append(s["token_logprobs"][0])
                decomposition[(fam, category(fa))][which + "_rest"].append(
                    sum(s["token_logprobs"][1:]) + s["end_logprob"])
                decomposition[(fam, category(fa))][which + "_end"].append(s["end_logprob"])

    def weighted_mean(rows, idx):
        tw = sum(w for *_, w in rows)
        return sum(r[idx] * r[-1] for r in rows) / tw if tw else float("nan")

    summary["matched_category_mass"] = {
        fam: {
            c: {
                "pairs": len(rows),
                "mean_flat": statistics.fmean(r[0] for r in rows),
                "mean_param": statistics.fmean(r[1] for r in rows),
                "visit_weighted_flat": weighted_mean(rows, 0),
                "visit_weighted_param": weighted_mean(rows, 1),
                "share_of_pairs_param_higher": sum(r[1] > r[0] for r in rows) / len(rows),
            }
            for c, rows in cats.items()
        }
        for fam, cats in cat_shift.items()
    }
    summary["critical_actions"] = {
        f"{fam}: {fa} | {pa}": {
            "pairs": len(rows),
            "mean_flat": statistics.fmean(r[0] for r in rows),
            "mean_param": statistics.fmean(r[1] for r in rows),
            "share_of_pairs_param_higher": sum(r[1] > r[0] for r in rows) / len(rows),
        }
        for (fam, fa, pa), rows in crit.items()
    }
    summary["logprob_decomposition"] = {
        f"{fam}/{cat}": {k: statistics.fmean(v) for k, v in d.items()}
        for (fam, cat), d in sorted(decomposition.items())
    }

    # --- 2b. 2x2 decomposition: list spelling x history spelling (pairs with history).
    swap = load("history_swap")
    cells = defaultdict(dict)  # pair_key -> cell -> P(look)
    for r in swap:
        cells[r["pair_key"]][r["rendering"]] = normalised(r, r["valid_actions"]).get("look")
    for key, both in pairs.items():
        if len(both) == 2 and key in cells:
            cells[key]["list_flat__history_flat"] = normalised(both["flat"], both["flat"]["valid_actions"]).get("look")
            cells[key]["list_param__history_param"] = normalised(both["param"], both["param"]["valid_actions"]).get("look")
    fam_of = {r["pair_key"]: r["family"] for r in swap}
    two_by_two = defaultdict(lambda: defaultdict(list))
    for key, c in cells.items():
        if len(c) == 4 and None not in c.values():
            for cell, v in c.items():
                two_by_two[fam_of[key]][cell].append(v)
                two_by_two["all"][cell].append(v)
    summary["look_2x2_list_by_history"] = {
        fam: {cell: describe(v) for cell, v in d.items()} for fam, d in two_by_two.items()
    }

    # --- 3. Tokenisation of every action string.
    tokens = {}
    for r in rep:
        for a, s in r["scores"].items():
            tokens.setdefault((r["family"], r["rendering"], a), s["tokens"])
    summary["tokenisation"] = {f"{f}|{rd}|{a}": t for (f, rd, a), t in sorted(tokens.items())}

    # --- 4. Hard Planning: token-level masking vs whole-string renormalisation.
    hp_rows = []
    for r in hp:
        valid = r["valid_actions"]
        whole_valid = normalised(r, valid)
        whole_canon = normalised(r, r["candidates"])
        hp_rows.append({
            "history": r["history"],
            "logged": r["logged_choices"],
            "whole_string_over_canonical": {a: whole_canon[a] for a in sorted(whole_canon, key=whole_canon.get, reverse=True)[:5]},
            "whole_string_over_valid": whole_valid,
            "masked_state_valid_T1": r["masked_state_valid"]["T1.0"]["probs"],
            "masked_state_valid_T0.2": r["masked_state_valid"]["T0.2"]["probs"],
            "canonical_path_mass_T1": r["masked_state_valid"]["T1.0"]["canonical_path_mass"],
        })
    summary["hard_planning"] = hp_rows
    agg = defaultdict(lambda: defaultdict(list))
    for row in hp_rows:
        for k in ("whole_string_over_valid", "masked_state_valid_T1", "masked_state_valid_T0.2"):
            for a, v in row[k].items():
                agg[k][a].append(v)
        agg["whole_string_over_canonical"]["move_east"].append(
            row["whole_string_over_canonical"].get("move_east", 0.0))
    summary["hard_planning_mean"] = {
        k: {a: statistics.fmean(v) for a, v in d.items()} for k, d in agg.items()
    }

    (OUTPUT_DIR / "score_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary)


def write_markdown(s: dict) -> None:
    L = ["# 7B action-probability analysis", ""]
    L += ["## Validation (top-scored action vs logged choice)", "", "| Rendering | Logged steps | Top = logged | Mean P(logged) |", "|---|---|---|---|"]
    for k, v in s["validation"].items():
        L.append(f"| {k} | {v['logged_steps']} | {v['top_scored_equals_logged_choice']:.1%} | {v['mean_normalised_prob_of_logged_choice']:.2f} |")
    L += ["", "## Matched pairs: probability mass by action type (flat → param)", "",
          "| Family | Type | Pairs | Mean flat | Mean param | Visit-weighted flat | Visit-weighted param | Pairs where param higher |", "|---|---|---|---|---|---|---|---|"]
    for fam in FAMILIES:
        for c, v in s["matched_category_mass"].get(fam, {}).items():
            L.append(f"| {fam} | {c} | {v['pairs']} | {v['mean_flat']:.3f} | {v['mean_param']:.3f} | {v['visit_weighted_flat']:.3f} | {v['visit_weighted_param']:.3f} | {v['share_of_pairs_param_higher']:.0%} |")
    L += ["", "## P(look): list spelling x history spelling (mean over matched states with history)", "",
          "| Family | n | list flat, hist flat | list flat, hist param | list param, hist flat | list param, hist param |", "|---|---|---|---|---|---|"]
    for fam, d in s["look_2x2_list_by_history"].items():
        g = lambda c: d.get(c, {}).get("mean", float("nan"))
        L.append(f"| {fam} | {d['list_flat__history_flat']['n']} | {g('list_flat__history_flat'):.3f} | {g('list_flat__history_param'):.3f} | {g('list_param__history_flat'):.3f} | {g('list_param__history_param'):.3f} |")
    L += ["", "## Goal-critical actions at matched prompts", "", "| Action (flat / param) | Pairs | Mean P flat | Mean P param | Pairs where param higher |", "|---|---|---|---|---|"]
    for k, v in s["critical_actions"].items():
        L.append(f"| {k} | {v['pairs']} | {v['mean_flat']:.3f} | {v['mean_param']:.3f} | {v['share_of_pairs_param_higher']:.0%} |")
    L += ["", "## Where the log-probability differs (mean over matched pairs, nats)", "",
          "| Family/type | first token flat | first token param | continuation+end flat | continuation+end param | end only flat | end only param |", "|---|---|---|---|---|---|---|"]
    for k, v in s["logprob_decomposition"].items():
        L.append(f"| {k} | {v['flat_first']:.2f} | {v['param_first']:.2f} | {v['flat_rest']:.2f} | {v['param_rest']:.2f} | {v['flat_end']:.2f} | {v['param_end']:.2f} |")
    L += ["", "## Tokenisation", ""]
    seen = set()
    for k, t in s["tokenisation"].items():
        fam, rd, a = k.split("|")
        if a in seen:
            continue
        seen.add(a)
        L.append(f"- `{a}` → {t}")
    L += ["", "## Hard Planning (7B), Great Hall with key: mean probabilities over prompts", ""]
    for k, d in s["hard_planning_mean"].items():
        L.append(f"- {k}: " + ", ".join(f"{a} {v:.3f}" for a, v in sorted(d.items(), key=lambda x: -x[1])))
    (OUTPUT_DIR / "score_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
