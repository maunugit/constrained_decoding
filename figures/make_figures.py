"""Generate the thesis figures from the frozen experiment artifacts.

Every figure is computed from files that already exist; nothing is rerun:
  - artifacts/final_thesis-experiments-v1/      (final logs)
  - artifacts/representation_analysis/          (7B action scores)
  - environment/puzzles/                         (maps, via the solver)

Style follows the UEF accessible-thesis template: sans-serif font, figures
readable in greyscale (every series has a marker/line style or direct label in
addition to colour), no information carried by colour alone.

Usage:
    uv run python -m figures.make_figures
Outputs PNG (300 dpi) and SVG to figures/output/.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from environment.solver import solve
from representation_analysis.common import (
    FAMILIES,
    OUTPUT_DIR as SCORE_DIR,
    episodes,
    load_puzzle,
)

OUT = Path(__file__).resolve().parent / "output"

# --- Style -----------------------------------------------------------------
FONT = "Arial"  # UEF template: Open Sans, or another sans-serif (Arial allowed)
TEXT_WIDTH_IN = 6.3  # ~16 cm; A4 text width with 2 cm / 1.5 cm margins is 17.5 cm

INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#ffffff"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots 1-3
GREY = "#8a8984"  # random baseline (not a categorical series)
BLUE_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": INK_3,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "svg.fonttype": "path",
})

FAMILY_LABEL = {
    "easy_linear": "Easy Linear",
    "medium_branching": "Medium Branching",
    "medium_backtracking": "Medium Backtracking",
    "moderate_legality": "Moderate Legality",
    "hard_planning": "Hard Planning",
}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}")


def hgrid(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# --- Figure 1: agent loop and where the constraint acts ---------------------
def fig_agent_loop() -> None:
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK_3, fill="#f6f6f4", strong=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    linewidth=1.6 if strong else 0.9, edgecolor=edge, facecolor=fill))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=8.2, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=7.2, color=INK_2, linespacing=1.4)

    def arrow(p, q, label=None, dx=0, dy=0, ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color=INK_2,
                                     shrinkA=1, shrinkB=1))
        if label:
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, label, fontsize=6.9, color=INK_2,
                    ha=ha, va="center", style="italic", linespacing=1.2)

    box(1, 38, 22, 20, "Environment", "deterministic\npuzzle state\nT(s, a) = (s′, r, d)")
    box(37, 38, 26, 20, "Prompt", "instructions\n+ observation\n+ valid-action list\n+ last 5 applied actions")
    box(77, 38, 22, 20, "Language model", "Qwen2.5-Instruct\n7B or 72B, Q4_K_M\n→ next-token logits")
    box(55, 2, 44, 27, "Decoding  (the only varied factor)",
        "Unconstrained: any token sequence\n"
        "Canonical Choice: restricted to the\npuzzle-wide action language\n"
        "State-valid Choice: restricted to the\nactions valid in the current state",
        edge=BLUE, fill="#eef4fc", strong=True)
    box(1, 2, 40, 27, "Game loop",
        "unparseable  →  attempt wasted\n"
        "recognised but illegal  →  attempt wasted\n"
        "legal  →  applied to the environment\n"
        "failed attempts are logged,\nbut never shown to the model")

    arrow((23.5, 48), (36.5, 48), "observation,\nvalid actions", dy=5.5)
    arrow((63.5, 48), (76.5, 48), "prompt", dy=2.5)
    arrow((88, 37.5), (88, 29.5), "logits", dx=1.5, ha="left")
    arrow((54.5, 15), (41.5, 15), "action\nstring", dy=4.5)
    arrow((12, 29.5), (12, 37.5), "legal action", dx=1.5, ha="left")
    save(fig, "fig01_agent_loop")


# --- Figure 2: puzzle maps ---------------------------------------------------
OFFSETS = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}


def puzzle_layout(module_rooms: dict, start: str) -> dict[str, tuple[int, int]]:
    pos = {start: (0, 0)}
    queue = deque([start])
    while queue:
        r = queue.popleft()
        for d, t in module_rooms[r].connections.items():
            if t not in pos:
                dx, dy = OFFSETS[d]
                pos[t] = (pos[r][0] + dx, pos[r][1] + dy)
                queue.append(t)
    return pos


def locked_edges(puzzle) -> set[frozenset]:
    """Connections that are blocked in at least one reachable state."""
    rooms = __import__(type(puzzle).__module__, fromlist=["ROOMS"]).ROOMS
    blocked = set()
    for state in solve(puzzle).state_map.values():
        valid = set(puzzle.get_valid_actions(state))
        for d, t in rooms[state.player_room].connections.items():
            if f"move_{d}" not in valid and f"move {d}" not in valid:
                blocked.add(frozenset((state.player_room, t)))
    return blocked


def fig_maps() -> None:
    names = [f"{f}_flat" for f in FAMILIES] + ["hard_planning_flat"]
    # One shared scale: 1 grid unit = UNIT inches in every panel.
    UNIT, BW, BH = 0.70, 0.86, 0.62
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.4))
    # Panels share one scale and are aligned by their top edge (x, top in figure fractions).
    W, H = fig.get_size_inches()
    slots = [(0.00, 0.93), (0.25, 0.93), (0.64, 0.93), (0.00, 0.56), (0.30, 0.56)]
    for name, (fx, ftop) in zip(names, slots):
        puzzle = load_puzzle(name)
        rooms = __import__(type(puzzle).__module__, fromlist=["ROOMS"]).ROOMS
        init = puzzle.create_initial_state()
        pos = puzzle_layout(rooms, init.player_room)
        locks = locked_edges(puzzle)
        state, path_rooms = init, [init.player_room]
        for a in puzzle.optimal_sequence:
            state, _, _ = puzzle.step(state, a)
            if state.player_room != path_rooms[-1]:
                path_rooms.append(state.player_room)
        goal_room = state.player_room
        opt_text = " ".join(puzzle.optimal_sequence)

        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        nx, ny = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        ax = fig.add_axes([fx, ftop - ny * UNIT / H, nx * UNIT / W, ny * UNIT / H])
        ax.set_xlim(min(xs) - 0.5, max(xs) + 0.5)
        ax.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
        ax.axis("off")
        for a, b in {frozenset((r, t)) for r in rooms for t in rooms[r].connections.values()}:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            ax.plot([x1, x2], [y1, y2], color=INK_3, linewidth=1.0, zorder=1)
            if frozenset((a, b)) in locks:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                if x1 == x2:   # vertical connection -> horizontal bar
                    ax.plot([mx - 0.12, mx + 0.12], [my, my], color=INK, linewidth=3.2, solid_capstyle="butt", zorder=3)
                else:
                    ax.plot([mx, mx], [my - 0.12, my + 0.12], color=INK, linewidth=3.2, solid_capstyle="butt", zorder=3)
        for r, (x, y) in pos.items():
            on_path = r in path_rooms
            ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH,
                                        boxstyle="round,pad=0.0,rounding_size=0.06",
                                        facecolor="#eef4fc" if on_path else "#f6f6f4",
                                        edgecolor=BLUE if on_path else INK_3,
                                        linewidth=1.3 if on_path else 0.7, zorder=2))
            tag = "START" if r == init.player_room else "GOAL" if r == goal_room else ""
            if tag:
                ax.text(x, y + BH / 2 - 0.07, tag, ha="center", va="top", fontsize=5.6, weight="bold",
                        color=BLUE, zorder=4)
            ax.text(x, y + 0.06, rooms[r].name, ha="center", va="center", fontsize=6.2, weight="bold",
                    color=INK, zorder=4)
            objs = sorted(init.room_objects.get(r, ()))
            needed = [o.replace("_", " ") for o in objs if o in opt_text or o.replace("_", " ") in opt_text]
            n_dis = len(objs) - len(needed)
            if needed:
                ax.text(x, y - 0.12, ", ".join(needed), ha="center", va="center", fontsize=5.9,
                        zorder=4, color=INK)
            if n_dis:
                ax.text(x + BW / 2 - 0.05, y - BH / 2 + 0.04, f"+{n_dis}", ha="right", va="bottom",
                        fontsize=5.6, zorder=4, color=INK_3)
        family = name.rsplit("_", 1)[0]
        ax.set_title(f"{FAMILY_LABEL[family]}\noptimum {len(puzzle.optimal_sequence)} actions",
                     fontsize=7.6, loc="left", pad=3)

    leg = fig.add_axes([0.70, 0.06, 0.30, 0.40])
    leg.axis("off")
    leg.set_xlim(0, 1)
    leg.set_ylim(0, 1)
    def room(y, on):
        leg.add_patch(FancyBboxPatch((0.02, y - 0.045), 0.16, 0.09, boxstyle="round,pad=0.0,rounding_size=0.02",
                                     facecolor="#eef4fc" if on else "#f6f6f4", edgecolor=BLUE if on else INK_3,
                                     linewidth=1.3 if on else 0.7))
    entries = [
        (lambda y: room(y, True), "room on the optimal route"),
        (lambda y: room(y, False), "detour or dead end"),
        (lambda y: (leg.plot([0.02, 0.18], [y, y], color=INK_3, linewidth=1.0),
                    leg.plot([0.10, 0.10], [y - 0.045, y + 0.045], color=INK, linewidth=3.2, solid_capstyle="butt")),
         "locked until a key or\ntool is used"),
        (lambda y: leg.text(0.10, y, "key", ha="center", va="center", fontsize=6.4, color=INK),
         "object needed for the goal"),
        (lambda y: leg.text(0.10, y, "+1", ha="center", va="center", fontsize=6.4, color=INK_3),
         "number of distractor\nobjects in the room"),
    ]
    for i, (draw, text) in enumerate(entries):
        y = 0.9 - i * 0.2
        draw(y)
        leg.text(0.24, y, text, va="center", fontsize=6.9, color=INK_2)
    save(fig, "fig02_puzzle_maps")


# --- Figure 3: success overview ------------------------------------------------
def fig_success() -> None:
    renderings = [f"{f}_{r}" for f in FAMILIES for r in ("flat", "param")] + ["hard_planning_flat"]
    agents = [("7b", "Qwen2.5-7B"), ("72b", "Qwen2.5-72B"), ("random", "Random valid")]
    grid = [[sum(e["success"] for e in episodes(a, r)) for a, _ in agents] for r in renderings]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=20, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v}/20", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if v >= 12 else INK, weight="bold" if j < 2 else "normal")
    ax.set_xticks(range(3), [lbl for _, lbl in agents])
    ax.xaxis.tick_top()
    ylabels = []
    for r in renderings:
        fam, rep = r.rsplit("_", 1)
        ylabels.append(f"{FAMILY_LABEL[fam]} ({'flat' if rep == 'flat' else 'param.'})")
    ax.set_yticks(range(len(renderings)), ylabels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for y in (1.5, 3.5, 5.5, 7.5):
        ax.axhline(y, color=SURFACE, linewidth=3)
    ax.axvline(1.5, color=SURFACE, linewidth=3)
    fig.text(0.02, 0.0, "Model columns: identical for all three decoding conditions (all 360 paired episode outcomes tied).",
             fontsize=7.2, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig03_success_overview")


# --- Figure 4: Hard Planning distance to goal ---------------------------------
def distance_profile(puzzle, solver, episode) -> list[int]:
    state = puzzle.create_initial_state()
    d = [solver.get_distance(state)]
    for s in episode["steps"]:
        if s["action_taken"] is not None:
            state, _, _ = puzzle.step(state, s["action_taken"])
        d.append(solver.get_distance(state))
    return d


def fig_hard_planning_distance() -> None:
    puzzle = load_puzzle("hard_planning_flat")
    solver = solve(puzzle)
    series = [
        ("7b", "unconstrained", "7B Unconstrained = Canonical Choice", BLUE, "-", "o"),
        ("7b", "state_valid_choice", "7B State-valid Choice", ORANGE, (0, (4, 2)), "s"),
        ("72b", "unconstrained", "72B (all conditions)", AQUA, (0, (1, 1.5)), "^"),
    ]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.0))
    for model, cond, label, color, ls, marker in series:
        profiles = [distance_profile(puzzle, solver, e) for e in episodes(model, "hard_planning_flat", cond)]
        n = max(len(p) for p in profiles)
        for p in profiles:
            ax.plot(range(len(p)), p, color=color, alpha=0.12, linewidth=0.7)
        mean = [statistics.fmean(p[i] if i < len(p) else 0 for p in profiles) for i in range(n)]
        ax.plot(range(n), mean, color=color, linewidth=2.0, linestyle=ls, marker=marker, markevery=10,
                markersize=4.5, label=label)
        if model == "7b":
            ax.annotate(label.replace(" = ", " =\n"), (n - 1, mean[n - 1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7.2, color=INK)
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.3, 13)
    ax.set_xlabel("Attempt number")
    ax.set_ylabel("Distance to goal (actions)")
    ax.axhline(11, color=INK_3, linewidth=0.7, linestyle=":")
    ax.text(0.5, 11.25, "start: 11 actions from the goal", fontsize=7.2, color=INK_2)
    hgrid(ax)
    ax.text(17.5, 7.3, "72B (all conditions):\nsolved in 20/20", fontsize=7.2, color=INK)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, handlelength=3.2, fontsize=7.6)
    fig.text(0.01, -0.03, "Thick lines: mean over 20 episodes (a solved 72B episode counts as 0 after it ends). "
             "Thin lines: individual episodes.", fontsize=7.2, color=INK_2)
    fig.tight_layout()
    save(fig, "fig04_hard_planning_distance")


# --- Figure 5: representation effect on `look` ---------------------------------
def fig_look_shift() -> None:
    logs = json.loads((SCORE_DIR / "log_analysis.json").read_text())
    scores = json.loads((SCORE_DIR / "score_summary.json").read_text())
    fams = list(FAMILIES)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.9), sharey=True)
    panels = [
        (a1, "(a) Share of logged 7B attempts\nthat were look",
         [logs["7b"][f]["flat"]["look_share"] for f in fams], [logs["7b"][f]["param"]["look_share"] for f in fams]),
        (a2, "(b) 7B probability of look,\nmatched prompts (model scoring)",
         [scores["matched_category_mass"][f]["look"]["mean_flat"] for f in fams],
         [scores["matched_category_mass"][f]["look"]["mean_param"] for f in fams]),
    ]
    for ax, title, flat, param in panels:
        for i, (f, p) in enumerate(zip(flat, param)):
            ax.plot([f, p], [i, i], color=INK_3, linewidth=1.2, zorder=1)
            ax.scatter(f, i, s=38, marker="o", facecolor=SURFACE, edgecolor=BLUE, linewidth=1.6, zorder=3)
            ax.scatter(p, i, s=40, marker="D", color=ORANGE, zorder=3)
            ax.text(p + 0.02, i, f"{p:.0%}", va="center", fontsize=7.4, color=INK)
            ax.text(f - 0.02, i, f"{f:.0%}", va="center", ha="right", fontsize=7.4, color=INK_2)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(0, 0.8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    a1.set_yticks(range(len(fams)), [FAMILY_LABEL[f] for f in fams])
    a1.invert_yaxis()
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE, markeredgecolor=BLUE, markeredgewidth=1.6,
                   label="flat spelling (move_east)"),
        plt.Line2D([], [], marker="D", linestyle="", color=ORANGE, label="parameterized spelling (move east)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig05_look_shift")


# --- Figure 6: token-level masking vs whole-string renormalisation ------------
def fig_masking() -> None:
    rows = [json.loads(l) for l in (SCORE_DIR / "scores_hard_planning.jsonl").read_text().splitlines()]

    def norm(r, acts):
        lp = {a: r["scores"][a]["logprob"] for a in acts}
        m = max(lp.values())
        z = sum(math.exp(v - m) for v in lp.values())
        return {a: math.exp(v - m) / z for a, v in lp.items()}

    # The recurring prompt behind the 594 illegal attempts.
    r = max(rows, key=lambda x: norm(x, x["candidates"])["move_east"])
    valid = ["look", "move_north", "move_south", "move_west", "unlock_cellar"]
    canon = norm(r, r["candidates"])
    whole = norm(r, valid)
    m1 = r["masked_state_valid"]["T1.0"]["probs"]
    m02 = r["masked_state_valid"]["T0.2"]["probs"]
    sv = {a.split(":")[1]: n for a, n in r["logged_choices"].items() if a.startswith("state_valid_choice")}
    n_sv = sum(sv.values())
    logged = {a: sv.get(a, 0) / n_sv for a in valid}
    acts = ["move_east"] + valid
    panels = [
        ("(a) model preference,\nall actions", {a: canon.get(a, 0) for a in acts}),
        ("(b) whole-string\nrenormalised", whole),
        ("(c) token-level\nmasking, T = 1", m1),
        ("(d) token-level\nmasking, T = 0.2", m02),
        (f"(e) logged State-valid\nchoices (n = {n_sv})", logged),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(TEXT_WIDTH_IN, 2.7), sharey=True)
    for ax, (title, probs) in zip(axes, panels):
        vals = [probs.get(a, 0.0) for a in acts]
        colors = [INK_3 if a == "move_east" else ORANGE if a == "unlock_cellar" else BLUE for a in acts]
        ax.barh(range(len(acts)), vals, color=colors, height=0.68)
        for i, v in enumerate(vals):
            if a_is_shown(acts[i], probs):
                ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=6.8, color=INK)
        ax.set_title(title, fontsize=7.2, weight="normal", color=INK)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(acts)), acts)
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.text(0.02, 0, "removed", va="center", fontsize=6.4, color=INK_3, style="italic")
    fig.text(0.01, -0.02, "Grey bar: the illegal action removed by State-valid Choice. "
             "Orange bar: unlock_cellar, the only action that makes progress.", fontsize=7, color=INK_2)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig06_masking_hard_planning")


def a_is_shown(action: str, probs: dict) -> bool:
    return action in probs


def main() -> None:
    fig_agent_loop()
    fig_maps()
    fig_success()
    fig_hard_planning_distance()
    fig_look_shift()
    fig_masking()


if __name__ == "__main__":
    main()
