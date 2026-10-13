"""Experiment 2 analysis: reduced action information (L0/L1/L2) vs Experiment 1.

Reads only frozen artifacts:
  artifacts/final_thesis-experiments-v1/final_qwen2.5_<size>_q4km/   (Experiment 1)
  artifacts/final_experiment2/stage*_qwen2.5_<size>_<level>/         (Experiment 2)
Levels that have not been run yet (e.g. L2, or a 3B model) are skipped, so the
script can simply be rerun after each new run.

Usage:
    uv run python -m analysis_exp2.analyze_exp2
Writes artifacts/experiment2_analysis/exp2_analysis.{json,md} and
figures/output/fig07_exp2_success.{png,svg}, fig08_exp2_critical_actions.{png,svg}.
"""

from __future__ import annotations

import glob
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from environment.solver import solve
from representation_analysis.common import load_puzzle

ROOT = Path(__file__).resolve().parent.parent
EXP1_DIR = ROOT / "artifacts" / "final_thesis-experiments-v1"
EXP2_DIR = ROOT / "artifacts" / "final_experiment2"
OUT_DIR = ROOT / "artifacts" / "experiment2_analysis"

PUZZLES = ["easy_linear_flat", "medium_branching_flat", "medium_backtracking_flat",
           "moderate_legality_flat", "hard_planning_flat"]
CONDITIONS = ["unconstrained", "canonical_choice", "state_valid_choice"]
COND_SHORT = {"unconstrained": "Unc", "canonical_choice": "Canon", "state_valid_choice": "SV"}
LEVELS = ["L0", "L1", "L2"]
LEVEL_LABEL = {
    "exp1": "Valid-action list (Exp. 1)",
    "L0": "L0: valid-action list + feedback",
    "L1": "L1: all puzzle actions + feedback",
    "L2": "L2: action format only + feedback",
}


# --- Loading ---------------------------------------------------------------------

def _log(path_glob: str) -> dict | None:
    paths = glob.glob(path_glob)
    if not paths:
        return None
    if len(paths) > 1:
        raise RuntimeError(f"Ambiguous: {paths}")
    return json.loads(Path(paths[0]).read_text())


def load_cells(size: str = "7b") -> dict:
    """cells[(level, puzzle)] = {condition: [episodes]} for every log that exists."""
    cells = {}
    for puzzle in PUZZLES:
        exp1 = _log(str(EXP1_DIR / f"final_qwen2.5_{size}_q4km" / f"experiment_*_{puzzle}.json"))
        if exp1:
            cells[("exp1", puzzle)] = {c["agent_type"]: c["episodes"] for c in exp1["results"]}
        for level in LEVELS:
            log = _log(str(EXP2_DIR / f"stage*_qwen2.5_{size}_{level}" / f"experiment_*_{puzzle}.json"))
            if log:
                assert log["prompt_variant"] == level, (level, puzzle)
                cells[(level, puzzle)] = {c["agent_type"]: c["episodes"] for c in log["results"]}
    return cells


# --- Statistics --------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (centre - half) / denom), min(1.0, (centre + half) / denom))


def exact_sign_test(a: int, b: int) -> float | None:
    """Two-sided exact binomial test on discordant pairs (= exact McNemar)."""
    n = a + b
    if n == 0:
        return None
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# --- Per-cell measures ---------------------------------------------------------------

def critical_actions(puzzle: str) -> list[str]:
    opt = load_puzzle(puzzle).optimal_sequence
    return [a for a in dict.fromkeys(opt) if a != "look" and not a.startswith("move")]


def distance_profile(puzzle_name: str, episode: dict) -> list[int]:
    puzzle = load_puzzle(puzzle_name)
    solver = _solver(puzzle_name)
    state = puzzle.create_initial_state()
    dist = [solver.get_distance(state)]
    for step in episode["steps"]:
        if step["action_taken"] is not None:
            state, _, _ = puzzle.step(state, step["action_taken"])
        dist.append(solver.get_distance(state))
    return dist


_SOLVERS: dict = {}


def _solver(name: str):
    if name not in _SOLVERS:
        _SOLVERS[name] = solve(load_puzzle(name))
    return _SOLVERS[name]


def parse_failure_kind(raw: str, action_space: list[str]) -> str:
    """Classify an unparseable unconstrained output."""
    text = raw.strip()
    if not text:
        return "empty"
    norm = re.sub(r"[\s_]+", "_", text.lower())
    if norm in action_space:
        return "separator_mismatch"
    verbs = {a.split("_")[0] for a in action_space}
    first = re.split(r"[\s_]+", text.lower())[0]
    if " " in text and len(text.split()) > 4:
        return "extra_text"
    if first in verbs:
        return "valid_verb_unknown_object"  # e.g. take_brass_key, open_cabinet
    return "unknown_verb"


def cell_measures(level: str, puzzle: str, episodes_by_cond: dict) -> dict:
    space = load_puzzle(puzzle).get_action_space()
    out = {}
    for cond in CONDITIONS:
        eps = episodes_by_cond[cond]
        steps = [s for e in eps for s in e["steps"]]
        n_att = len(steps)
        k = sum(e["success"] for e in eps)
        profiles = [distance_profile(puzzle, e) for e in eps]
        failures = Counter(
            parse_failure_kind(s["raw_output"], space) for s in steps if not s["was_parseable"]
        )
        out[cond] = {
            "successes": k,
            "episodes": len(eps),
            "wilson_95": wilson(k, len(eps)),
            "attempts": n_att,
            "parse_failures": sum(not s["was_parseable"] for s in steps),
            "illegal": sum(s["was_parseable"] and not s["was_legal"] for s in steps),
            "mean_steps": statistics.fmean(len(e["steps"]) for e in eps),
            "start_distance": profiles[0][0],
            "mean_best_distance": statistics.fmean(min(p) for p in profiles),
            "mean_final_distance": statistics.fmean(p[-1] for p in profiles),
            "progress_rate": statistics.fmean(
                sum(b < a for a, b in zip(p, p[1:])) / (len(p) - 1) for p in profiles
            ),
            "parse_failure_kinds": dict(failures),
        }
    out["unc_canon_identical_trajectories"] = sum(
        [s["raw_output"] for s in a["steps"]] == [s["raw_output"] for s in b["steps"]]
        for a, b in zip(episodes_by_cond["unconstrained"], episodes_by_cond["canonical_choice"])
    )
    return out


def paired(episodes_by_cond: dict, a: str, b: str) -> dict:
    sa = [e["success"] for e in episodes_by_cond[a]]
    sb = [e["success"] for e in episodes_by_cond[b]]
    a_only = sum(x and not y for x, y in zip(sa, sb))
    b_only = sum(y and not x for x, y in zip(sa, sb))
    return {f"{COND_SHORT[a]}_only": a_only, f"{COND_SHORT[b]}_only": b_only,
            "exact_p": exact_sign_test(a_only, b_only)}


def critical_uptake(puzzle: str, episodes: list[dict]) -> dict:
    """For each goal-critical interaction: times chosen / times it was valid."""
    res = {}
    for action in critical_actions(puzzle):
        offered = chosen = 0
        for e in episodes:
            for s in e["steps"]:
                if action in s["valid_actions"]:
                    offered += 1
                    chosen += s["raw_output"] == action
        res[action] = [chosen, offered]
    return res


def repeat_after_failure(episodes: list[dict]) -> list[int]:
    """[repeated, total]: after a failed attempt, is the next output identical?"""
    rep = tot = 0
    for e in episodes:
        st = e["steps"]
        for prev, cur in zip(st, st[1:]):
            if prev["action_taken"] is None:
                tot += 1
                rep += cur["raw_output"] == prev["raw_output"]
    return [rep, tot]


# --- Report ------------------------------------------------------------------------------

def analyse(size: str = "7b") -> dict:
    cells = load_cells(size)
    levels = ["exp1"] + [lv for lv in LEVELS if any((lv, p) in cells for p in PUZZLES)]
    result = {"model": size, "levels_present": levels, "cells": {}, "pooled_paired": {}}
    order = {lv: i for i, lv in enumerate(["exp1", *LEVELS])}
    for (level, puzzle), eps in sorted(cells.items(), key=lambda kv: (order[kv[0][0]], PUZZLES.index(kv[0][1]))):
        m = cell_measures(level, puzzle, eps)
        m["paired"] = {
            "unc_vs_canon": paired(eps, "unconstrained", "canonical_choice"),
            "canon_vs_sv": paired(eps, "canonical_choice", "state_valid_choice"),
        }
        m["critical_uptake"] = {c: critical_uptake(puzzle, eps[c]) for c in CONDITIONS}
        m["repeat_after_failure"] = {c: repeat_after_failure(eps[c]) for c in CONDITIONS}
        result["cells"][f"{level}|{puzzle}"] = m
    for level in levels:
        for key, (a, b) in {"unc_vs_canon": ("Unc", "Canon"), "canon_vs_sv": ("Canon", "SV")}.items():
            xs = [result["cells"][f"{level}|{p}"]["paired"][key] for p in PUZZLES
                  if f"{level}|{p}" in result["cells"]]
            a_only = sum(x[f"{a}_only"] for x in xs)
            b_only = sum(x[f"{b}_only"] for x in xs)
            result["pooled_paired"][f"{level}|{key}"] = {
                f"{a}_only": a_only, f"{b}_only": b_only, "exact_p": exact_sign_test(a_only, b_only),
                "puzzles": len(xs)}
    return result


def to_markdown(r: dict) -> str:
    L = [f"# Experiment 2 analysis (Qwen2.5-{r['model'].upper()})", "",
         "Levels present: " + ", ".join(LEVEL_LABEL[lv] for lv in r["levels_present"]),
         "", "L0 was run on hard_planning_flat only; elsewhere L0 is identical to Exp. 1 "
         "(no failures, so no feedback is ever shown; verified by exact replay).", ""]
    L += ["## Success (episodes out of 20, 95% Wilson interval)", "",
          "| Level | Puzzle | Unconstrained | Canonical | State-valid |", "|---|---|---|---|---|"]
    for key, m in r["cells"].items():
        lv, pz = key.split("|")
        cells = [f"{m[c]['successes']}/20 [{m[c]['wilson_95'][0]:.0%}, {m[c]['wilson_95'][1]:.0%}]"
                 for c in CONDITIONS]
        L.append(f"| {lv} | {pz} | " + " | ".join(cells) + " |")
    L += ["", "## Output compliance (share of attempts)", "",
          "| Level | Puzzle | Parse fail Unc | Illegal Unc | Illegal Canon | Illegal SV | Unc = Canon trajectories |",
          "|---|---|---|---|---|---|---|"]
    for key, m in r["cells"].items():
        lv, pz = key.split("|")
        u, c, s = (m[x] for x in CONDITIONS)
        L.append(f"| {lv} | {pz} | {u['parse_failures']}/{u['attempts']} ({u['parse_failures']/u['attempts']:.1%}) "
                 f"| {u['illegal']/u['attempts']:.1%} | {c['illegal']/c['attempts']:.1%} | {s['illegal']/s['attempts']:.1%} "
                 f"| {m['unc_canon_identical_trajectories']}/20 |")
    L += ["", "## Paired success contrasts (discordant seed pairs; exact sign test)", "",
          "| Level | Contrast | Pooled over puzzles | p |", "|---|---|---|---|"]
    for key, v in r["pooled_paired"].items():
        lv, contrast = key.split("|")
        counts = ", ".join(f"{k} {v[k]}" for k in v if k.endswith("_only"))
        p = "—" if v["exact_p"] is None else f"{v['exact_p']:.3g}"
        L.append(f"| {lv} | {contrast} | {counts} ({v['puzzles']} puzzles) | {p} |")
    L += ["", "## Goal-critical interactions: times chosen / times valid", ""]
    for key, m in r["cells"].items():
        lv, pz = key.split("|")
        parts = []
        for action in m["critical_uptake"]["unconstrained"]:
            vals = " / ".join(f"{COND_SHORT[c]} {m['critical_uptake'][c][action][0]}/{m['critical_uptake'][c][action][1]}"
                              for c in CONDITIONS)
            parts.append(f"`{action}`: {vals}")
        L.append(f"- **{lv} {pz}** — " + "; ".join(parts))
    L += ["", "## Progress (solver distance to goal)", "",
          "| Level | Puzzle | Start | Best (Unc/Canon/SV) | Final (Unc/Canon/SV) |", "|---|---|---|---|---|"]
    for key, m in r["cells"].items():
        lv, pz = key.split("|")
        best = "/".join(f"{m[c]['mean_best_distance']:.1f}" for c in CONDITIONS)
        fin = "/".join(f"{m[c]['mean_final_distance']:.1f}" for c in CONDITIONS)
        L.append(f"| {lv} | {pz} | {m['unconstrained']['start_distance']} | {best} | {fin} |")
    L += ["", "## Repetition after a failed attempt (next output identical / failures)", ""]
    for key, m in r["cells"].items():
        lv, pz = key.split("|")
        vals = [f"{COND_SHORT[c]} {m['repeat_after_failure'][c][0]}/{m['repeat_after_failure'][c][1]}"
                for c in CONDITIONS if m["repeat_after_failure"][c][1]]
        if vals:
            L.append(f"- {lv} {pz}: " + ", ".join(vals))
    L += ["", "## Parse-failure kinds (unconstrained)", ""]
    for key, m in r["cells"].items():
        kinds = m["unconstrained"]["parse_failure_kinds"]
        if kinds:
            L.append(f"- {key.replace('|', ' ')}: {kinds}")
    return "\n".join(L) + "\n"


def make_figures(r: dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from figures.make_figures import AQUA, BLUE, GRID, INK, INK_2, INK_3, ORANGE, SURFACE, TEXT_WIDTH_IN, save

    colors = {"unconstrained": BLUE, "canonical_choice": ORANGE, "state_valid_choice": AQUA}
    hatches = {"unconstrained": "", "canonical_choice": "////", "state_valid_choice": "...."}
    levels = [lv for lv in r["levels_present"] if lv != "L0"]
    short = {"easy_linear_flat": "Easy Linear", "medium_branching_flat": "Medium Branching",
             "medium_backtracking_flat": "Medium Backtracking", "moderate_legality_flat": "Moderate Legality",
             "hard_planning_flat": "Hard Planning"}

    # Figure 7: success by information level and condition.
    fig, axes = plt.subplots(1, len(levels), figsize=(TEXT_WIDTH_IN, 2.9), sharey=True)
    axes = [axes] if len(levels) == 1 else list(axes)
    for ax, lv in zip(axes, levels):
        for i, pz in enumerate(PUZZLES):
            m = r["cells"].get(f"{lv}|{pz}")
            if not m:
                continue
            for j, cond in enumerate(CONDITIONS):
                y = i + (j - 1) * 0.26
                v = m[cond]["successes"]
                ax.barh(y, v, height=0.24, color=colors[cond], hatch=hatches[cond],
                        edgecolor=SURFACE, linewidth=0.6)
                ax.text(v + 0.4, y, str(v), va="center", fontsize=6.4, color=INK)
        title = "Valid-action list\n(Exp. 1, no feedback)" if lv == "exp1" else \
            LEVEL_LABEL[lv].replace(" + feedback", "\n+ feedback")
        ax.set_title(title, fontsize=8.2)
        ax.set_xlim(0, 22.5)
        ax.set_xticks([0, 10, 20])
        ax.set_xlabel("Successes (of 20)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(PUZZLES)), [short[p] for p in PUZZLES])
    axes[0].invert_yaxis()
    handles = [Patch(facecolor=colors[c], hatch=hatches[c], edgecolor=SURFACE, label=lbl)
               for c, lbl in zip(CONDITIONS, ["Unconstrained", "Canonical Choice", "State-valid Choice"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.05))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig07_exp2_success")

    # Figure 8: uptake of the critical interaction, one panel per information level.
    rows = [("medium_branching_flat", "use_scroll"), ("moderate_legality_flat", "use_key_on_chest"),
            ("medium_backtracking_flat", "use_key"), ("easy_linear_flat", "unlock_chest"),
            ("hard_planning_flat", "unlock_cellar")]
    panels = [("exp1", [("unconstrained", "All conditions", INK_2, "")])]
    for lv in [x for x in levels if x != "exp1"]:
        panels.append((lv, [("unconstrained", "Unconstrained", BLUE, ""),
                            ("state_valid_choice", "State-valid", AQUA, "....")]))
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH_IN, 3.3), sharey=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (lv, series) in zip(axes, panels):
        width = 0.7 / len(series)
        for i, (pz, action) in enumerate(rows):
            for j, (cond, label, color, hatch) in enumerate(series):
                m = r["cells"].get(f"{lv}|{pz}")
                if not m:
                    continue
                chosen, offered = m["critical_uptake"][cond][action]
                share = chosen / offered if offered else 0.0
                y = i + (j - (len(series) - 1) / 2) * width
                ax.barh(y, share, height=width * 0.9, color=color, hatch=hatch, edgecolor=SURFACE,
                        linewidth=0.6, label=label if i == 0 else None)
                txt = f"{chosen}/{offered}" if offered else "state never reached"
                ax.text(min(share, 0.62) + 0.03, y, txt, va="center", fontsize=6.2,
                        color=INK if offered else INK_3)
        title = "With valid-action list\n(Exp. 1)" if lv == "exp1" else LEVEL_LABEL[lv].split(" + ")[0].replace(": ", ":\n")
        ax.set_title(title, fontsize=8)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.PercentFormatter(1.0, decimals=0))
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if len(series) > 1:
            ax.legend(loc="lower right", fontsize=6.6, handlelength=1.6)
    axes[0].set_yticks(range(len(rows)), [f"{a}\n({short[p]})" for p, a in rows], fontsize=7.2)
    axes[0].invert_yaxis()
    fig.supxlabel("Share of steps where the action was possible and the model chose it", fontsize=8,
                  color=INK_2)
    fig.tight_layout()
    save(fig, "fig08_exp2_critical_actions")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for size in ("7b", "3b"):
        if not glob.glob(str(EXP2_DIR / f"stage*_qwen2.5_{size}_*")):
            continue
        r = analyse(size)
        (OUT_DIR / f"exp2_analysis_{size}.json").write_text(json.dumps(r, indent=2))
        md = to_markdown(r)
        (OUT_DIR / f"exp2_analysis_{size}.md").write_text(md)
        print(md)
        if size == "7b":
            make_figures(r)


if __name__ == "__main__":
    main()
