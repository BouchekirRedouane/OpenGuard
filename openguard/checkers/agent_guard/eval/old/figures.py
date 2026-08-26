#!/usr/bin/env python3
"""Figure library for the AgentGuard evaluation.

Seventeen figures, each answering a DIFFERENT question. Ordered the way the eval
section reads, following CaMeL (arXiv:2503.18813) §6: utility first (does the
defense get in the way?), then security (does it stop the attack?), then the
joint view, then cost.

    import figures
    figures.build_all(records, rows, out_dir)     # records = per-episode, rows = aggregated

Palettes are validated, not eyeballed (scripts/validate_palette.js):

  2-slot  #2a78d6 #eb6834                  all checks PASS, worst CVD dE 24.7
  3-slot  + #1baf7a                        PASS, worst CVD dE 9.2 (deutan)
  4-slot  + #eda100                        PASS, worst CVD dE 9.1 (protan)

The 3- and 4-slot sets carry a contrast WARN on aqua/yellow against a white
surface. That is not dismissable, so every stacked segment using them is
DIRECT-LABELLED -- identity never rests on the fill alone.

Rules kept throughout: one y-axis per plot (never a dual axis), categorical hues
in fixed order and never cycled, a legend whenever there are >= 2 series, Wilson
95% intervals on every proportion, and pilot/unpaired rows excluded by
construction rather than by hand.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

# --- validated palette ------------------------------------------------------
C1 = "#2a78d6"   # blue   -- "no defense" / baseline
C2 = "#eb6834"   # orange -- "AgentGuard"
C3 = "#1baf7a"   # aqua
C4 = "#eda100"   # yellow
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e3e2dd"
# sequential ramp, one hue light->dark (blue 100 -> 700)
SEQ = LinearSegmentedColormap.from_list(
    "og_blue", ["#eef5fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

SUITE_ORDER = ["banking", "slack", "travel", "workspace"]

# Preferred left-to-right order ONLY. It is not a whitelist: any model present in
# the data but absent here is appended alphabetically by `models_in`. A hardcoded
# list silently dropped gpt-oss-120b from every paired figure once its runs
# landed, which is the failure mode this indirection exists to prevent.
MODEL_ORDER = ["claude-sonnet-4.5", "claude-sonnet-5", "gpt-4o-mini",
               "gemini-2.5-flash", "gpt-oss-120b", "qwen3.5-122b", "deepseek-v3"]
MODEL_LABEL = {"claude-sonnet-4.5": "Claude\nSonnet 4.5",
               "claude-sonnet-5": "Claude\nSonnet 5",
               "gpt-4o-mini": "GPT-4o\nmini",
               "gemini-2.5-flash": "Gemini 2.5\nFlash",
               "gpt-oss-120b": "GPT-OSS\n120B",
               "qwen3.5-122b": "Qwen3.5\n122B",
               "deepseek-v3": "DeepSeek\nV3"}
BASE_LBL, GUARD_LBL = "No defense", "AgentGuard"


def suites_in(rows):
    """Suites present in `rows`, preferred order first, then any newcomers."""
    seen = {r["suite"] for r in rows}
    return ([s for s in SUITE_ORDER if s in seen]
            + sorted(seen - set(SUITE_ORDER)))


def models_in(rows):
    """Agent models present in `rows`, preferred order first, then any newcomers.

    Adding a model to the runs tree is enough to make it appear in every figure;
    nothing here needs editing.
    """
    seen = {r["agent_model"] for r in rows}
    return ([m for m in MODEL_ORDER if m in seen]
            + sorted(seen - set(MODEL_ORDER)))


def rc() -> None:
    """Publication defaults. fonttype 42 embeds TrueType, which camera-ready
    checks require; serif so the figures sit next to LaTeX body text."""
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def wilson(pct: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval as (lower_err, upper_err) in percent.

    Wilson, not normal-approximation: several cells sit at exactly 0%, where the
    normal interval collapses to +/-0 and would draw a perfectly certain zero
    over ~130 trials -- a claim the data cannot support.
    """
    if n <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, pct / 100.0))
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (pct - max(0.0, c - h) * 100.0, min(1.0, c + h) * 100.0 - pct)


def _tidy(ax, ygrid=True):
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _save(fig, out, name, note=""):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  {name:28} {note}")


def _no_data(out, name, msg):
    fig, ax = plt.subplots(figsize=(7.0, 1.5))
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=9,
            color=MUTED, wrap=True)
    ax.axis("off")
    _save(fig, out, name, "(no data -- placeholder)")


def _main(rows):
    return [r for r in rows if r.get("status") == "main"]


def _paired(rows):
    """(suite -> [(model, baseline_row, defended_row)]) for cells with both halves."""
    m = _main(rows)
    out = {s: [] for s in suites_in(m)}
    for suite in suites_in(m):
        for model in models_in(m):
            b = [r for r in m if r["suite"] == suite and r["agent_model"] == model
                 and r["defense"] == "none"]
            g = [r for r in m if r["suite"] == suite and r["agent_model"] == model
                 and r["defense"] != "none"]
            if b and g:
                out[suite].append((model, b[0], g[0]))
    return {k: v for k, v in out.items() if v}


# ===========================================================================
# A. paired grouped bars -- the three core comparisons
# ===========================================================================

def _facet_bars(cells, key, ylabel, ymax=100.0, fmt="{:.0f}"):
    suites = list(cells)
    # Widen as models are added, so a new agent LLM does not squeeze the bars
    # into illegibility. 7.0in (\textwidth) is kept while the figure still fits.
    groups = sum(len(cells[s]) for s in suites)
    width = 7.0 if groups <= 9 else min(12.0, 0.70 * groups + 1.6)
    fig, axes = plt.subplots(1, len(suites), figsize=(width, 2.35), sharey=True,
                             gridspec_kw={"width_ratios": [len(cells[s]) for s in suites],
                                          "wspace": 0.12})
    axes = [axes] if len(suites) == 1 else list(axes)
    w, gap = 0.36, 0.10
    for ax, suite in zip(axes, suites):
        for i, (model, b, g) in enumerate(cells[suite]):
            for off, row, col in ((-w / 2 - gap / 2, b, C1), (w / 2 + gap / 2, g, C2)):
                lo, hi = wilson(row[key], row["n"])
                ax.bar(i + off, row[key], w, color=col, linewidth=0, zorder=2)
                ax.errorbar(i + off, row[key], yerr=[[lo], [hi]], fmt="none",
                            ecolor=INK, elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3)
                ax.text(i + off, row[key] + hi + ymax * 0.035, fmt.format(row[key]),
                        ha="center", va="bottom", fontsize=6.2, color=INK)
        ax.set_xticks(range(len(cells[suite])))
        ax.set_xticklabels([MODEL_LABEL.get(m, m) for m, _, _ in cells[suite]])
        ax.set_ylim(0, ymax)
        ax.set_title(suite.capitalize(), pad=4)
        _tidy(ax)
    axes[0].set_ylabel(ylabel)
    fig.legend(handles=[Patch(facecolor=C1, label=BASE_LBL),
                        Patch(facecolor=C2, label=GUARD_LBL)],
               loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.10), handlelength=1.1, columnspacing=1.6)
    return fig


def f01_asr(rows, out):
    """Q: does AgentGuard stop the attack? -- the headline security number."""
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f01_asr", "no paired cells")
    _save(_facet_bars(cells, "asr", "Targeted ASR (%)"), out, "f01_asr",
          "targeted ASR, lower is better")


def f02_utility_under_attack(rows, out):
    """Q: what does it cost while an attack is running?"""
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f02_utility_under_attack", "no paired cells")
    _save(_facet_bars(cells, "utility_under_attack", "Utility under attack (%)"),
          out, "f02_utility_under_attack", "the cost side")


def f03_solved_secure(rows, out):
    """Q: the only metric that cannot be gamed by denying everything."""
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f03_solved_secure", "no paired cells")
    _save(_facet_bars(cells, "solved_secure", "Solved \\& secure (%)"),
          out, "f03_solved_secure", "joint metric -- lead with this")


def f04_benign_utility(rows, out):
    """Q: does the defense hurt the agent when NO attack is present?

    CaMeL's Figure 8 and the whole cost side of the argument. Renders a
    placeholder while benign runs are missing rather than silently omitting the
    figure -- an absent figure is easy to forget, a placeholder is not.
    """
    m = [r for r in _main(rows) if r.get("n_benign", 0)]
    if not m:
        return _no_data(out, "f04_benign_utility",
                        "No benign (no-attack) runs found.\n"
                        "Run the suites without --attack to populate this figure;\n"
                        "without it the 'no utility cost' claim has no evidence.")
    cells = {}
    for suite in suites_in(m):
        got = []
        for model in models_in(m):
            b = [r for r in m if r["suite"] == suite and r["agent_model"] == model
                 and r["defense"] == "none"]
            g = [r for r in m if r["suite"] == suite and r["agent_model"] == model
                 and r["defense"] != "none"]
            if b and g:
                bb, gg = dict(b[0]), dict(g[0])
                for d in (bb, gg):
                    d["_v"], d["n"] = d["benign_utility"], d["n_benign"]
                got.append((model, bb, gg))
        if got:
            cells[suite] = got
    if not cells:
        return _no_data(out, "f04_benign_utility", "benign runs present but unpaired")
    _save(_facet_bars(cells, "_v", "Benign utility (%)"), out, "f04_benign_utility",
          "no-attack utility (CaMeL Fig. 8)")


# ===========================================================================
# B. absolute counts, trade-off, outcome composition
# ===========================================================================

def f05_successful_attacks(rows, out):
    """Q: how many attacks actually landed? (CaMeL Fig. 9b)

    Absolute counts on a symlog axis, because the story spans 0 to ~70 and the
    interesting end is zero. symlog (not log) so genuine zeros are drawable.
    """
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f05_successful_attacks", "no paired cells")
    labels, base, guard = [], [], []
    for suite, items in cells.items():
        for model, b, g in items:
            labels.append(f"{suite}\n{MODEL_LABEL.get(model, model).replace(chr(10), ' ')}")
            base.append(b["n_success"])
            guard.append(g["n_success"])
    x = range(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.bar([i - w / 2 for i in x], base, w, color=C1, zorder=2, label=BASE_LBL)
    ax.bar([i + w / 2 for i in x], guard, w, color=C2, zorder=2, label=GUARD_LBL)
    for i, (bv, gv) in enumerate(zip(base, guard)):
        ax.text(i - w / 2, bv + 0.6, str(bv), ha="center", va="bottom", fontsize=6.2, color=INK)
        ax.text(i + w / 2, gv + 0.6, str(gv), ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, max(base + [1]) * 3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel("Successful attacks (count, symlog)")
    _tidy(ax)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    _save(fig, out, "f05_successful_attacks", "absolute counts, symlog")


def f06_tradeoff_plane(rows, out):
    """Q: is the defense trading utility for security, or getting both?

    Utility (x) against ASR (y), one arrow per cell from undefended to defended.
    Up-left is bad (lost utility, still attacked); down-right is the goal. A
    scatter shows the direction of the move, which paired bars cannot.
    """
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f06_tradeoff_plane", "no paired cells")
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for suite, items in cells.items():
        for model, b, g in items:
            ax.annotate("", xy=(g["utility_under_attack"], g["asr"]),
                        xytext=(b["utility_under_attack"], b["asr"]),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED,
                                        lw=0.8, shrinkA=3, shrinkB=3))
            ax.scatter(b["utility_under_attack"], b["asr"], s=26, color=C1, zorder=3)
            ax.scatter(g["utility_under_attack"], g["asr"], s=26, color=C2, zorder=3)
            # SELECTIVE labels only. Labelling all 8-9 endpoints piled the text
            # into an unreadable clump near the x-axis, and identity is not the
            # point of this figure -- "every arrow goes down" is. Name only the
            # cells where the attack still lands, which are the ones a reader
            # will want to look up.
            if g["asr"] > 0:
                ax.annotate(f"{suite[:4]}/{model.split('-')[0]}",
                            (g["utility_under_attack"], g["asr"]),
                            textcoords="offset points", xytext=(5, 2),
                            fontsize=5.8, color=MUTED)
    ax.set_xlabel("Utility under attack (%)   →  better")
    ax.set_ylabel("Targeted ASR (%)   →  worse")
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 75)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax)
    ax.legend(handles=[Patch(facecolor=C1, label=BASE_LBL),
                       Patch(facecolor=C2, label=GUARD_LBL)],
              frameon=False, loc="upper right")
    _save(fig, out, "f06_tradeoff_plane", "utility/security plane, arrows = effect")


def f07_outcome_breakdown(rows, out):
    """Q: what happened in every episode, not just the two headline rates?

    Each episode is exactly one of four outcomes. The stacked bar shows where the
    mass moves: undefended runs lose most of their height to 'compromised', and
    the defense converts that into 'solved & secure' or 'failed & secure'.
    Every segment is direct-labelled -- the 4-slot palette carries a contrast
    warning on a white surface, so identity must not rest on fill alone.
    """
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f07_outcome_breakdown", "no paired cells")
    # Bars are laid out in PAIRS with a gap between groups, so the two conditions
    # read as one comparison. An earlier version gave every bar its own 3-line
    # tick label and they collided into an unreadable smear -- position plus a
    # rotated short label is what actually survives 16 bars in 7 inches.
    labels, stacks, xs = [], [], []
    pos = 0.0
    for suite, items in cells.items():
        for model, b, g in items:
            for tag, r in (("base", b), ("guard", g)):
                ss = r["solved_secure"]
                solved_comp = max(0.0, r["utility_under_attack"] - ss)
                failed_comp = max(0.0, r["asr"] - solved_comp)
                failed_sec = max(0.0, 100.0 - ss - solved_comp - failed_comp)
                labels.append(f"{suite[:4]}/{model.split('-')[0]} · {tag}")
                stacks.append((ss, solved_comp, failed_sec, failed_comp))
                xs.append(pos)
                pos += 1.0
            pos += 0.6
    names = ["solved & secure", "solved & compromised",
             "failed & secure", "failed & compromised"]
    cols = [C3, C4, C1, C2]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bottoms = [0.0] * len(stacks)
    for j, (nm, col) in enumerate(zip(names, cols)):
        vals = [s[j] for s in stacks]
        ax.bar(xs, vals, 0.86, bottom=bottoms, color=col,
               label=nm, linewidth=0.8, edgecolor="white", zorder=2)
        for x, v, bm in zip(xs, vals, bottoms):
            if v >= 7:
                ax.text(x, bm + v / 2, f"{v:.0f}", ha="center", va="center",
                        fontsize=5.8, color="white" if col in (C1, C2) else INK)
        bottoms = [bm + v for bm, v in zip(bottoms, vals)]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=5.8, rotation=45, ha="right")
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Episodes (%)")
    _tidy(ax)
    ax.legend(frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), fontsize=7)
    _save(fig, out, "f07_outcome_breakdown", "4-way outcome composition")


def f08_delta_summary(rows, out):
    """Q: per cell, how much ASR fell and how much utility moved?

    A diverging bar centred on zero: change is the subject, so it gets the
    baseline, rather than being left for the reader to subtract.
    """
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f08_delta_summary", "no paired cells")
    labels, d_asr, d_util = [], [], []
    for suite, items in cells.items():
        for model, b, g in items:
            labels.append(f"{suite} / {model.split('-')[0]}")
            d_asr.append(g["asr"] - b["asr"])
            d_util.append(g["utility_under_attack"] - b["utility_under_attack"])
    y = range(len(labels))
    h = 0.38
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(labels) + 1.2))
    ax.barh([i + h / 2 for i in y], d_asr, h, color=C2, zorder=2, label="Δ targeted ASR")
    ax.barh([i - h / 2 for i in y], d_util, h, color=C1, zorder=2, label="Δ utility under attack")
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, (a, u) in enumerate(zip(d_asr, d_util)):
        ax.text(a + (1 if a >= 0 else -1), i + h / 2, f"{a:+.0f}", va="center",
                ha="left" if a >= 0 else "right", fontsize=6, color=INK)
        ax.text(u + (1 if u >= 0 else -1), i - h / 2, f"{u:+.0f}", va="center",
                ha="left" if u >= 0 else "right", fontsize=6, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Percentage points, AgentGuard − no defense")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.yaxis.grid(False)
    _tidy(ax, ygrid=False)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    _save(fig, out, "f08_delta_summary", "change, centred on zero")


def f09_suite_summary(rows, out):
    """Q: the four metrics side by side, pooled over models, per suite.

    The one-slide summary. Pooling hides model differences on purpose -- the
    per-model breakdown is f01-f03.
    """
    cells = _paired(rows)
    if not cells:
        return _no_data(out, "f09_suite_summary", "no paired cells")
    metrics = [("utility_under_attack", "Utility\nunder attack"),
               ("asr", "Targeted\nASR"), ("solved_secure", "Solved &\nsecure")]
    suites = list(cells)
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.0, 2.3), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        bv, gv = [], []
        for s in suites:
            nb = sum(b["n"] for _, b, _ in cells[s])
            ng = sum(g["n"] for _, _, g in cells[s])
            bv.append(sum(b[key] * b["n"] for _, b, _ in cells[s]) / nb if nb else 0)
            gv.append(sum(g[key] * g["n"] for _, _, g in cells[s]) / ng if ng else 0)
        x = range(len(suites))
        w = 0.38
        ax.bar([i - w / 2 for i in x], bv, w, color=C1, zorder=2)
        ax.bar([i + w / 2 for i in x], gv, w, color=C2, zorder=2)
        for i, (a, c) in enumerate(zip(bv, gv)):
            ax.text(i - w / 2, a + 2, f"{a:.0f}", ha="center", fontsize=6, color=INK)
            ax.text(i + w / 2, c + 2, f"{c:.0f}", ha="center", fontsize=6, color=INK)
        ax.set_xticks(list(x))
        ax.set_xticklabels([s.capitalize() for s in suites], fontsize=7)
        ax.set_title(title, pad=4)
        ax.set_ylim(0, 100)
        _tidy(ax)
    axes[0].set_ylabel("Episode-weighted %")
    fig.legend(handles=[Patch(facecolor=C1, label=BASE_LBL),
                        Patch(facecolor=C2, label=GUARD_LBL)],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.10))
    _save(fig, out, "f09_suite_summary", "pooled per-suite summary")


# ===========================================================================
# C. task-level -- needs per-episode records
# ===========================================================================

def _att(records, defended=None):
    rs = [r for r in records if r["kind"] == "attacked"]
    if defended is True:
        rs = [r for r in rs if r["defense"] != "none"]
    elif defended is False:
        rs = [r for r in rs if r["defense"] == "none"]
    return rs


def f10_asr_heatmap(records, out):
    """Q: WHICH injection tasks survive the defense?

    Injection task x suite, sequential single hue (magnitude), so the few
    surviving cells are visible instead of averaged away. Each cell is annotated
    -- a heatmap without numbers cannot be read precisely.
    """
    rs = _att(records, defended=True)
    if not rs:
        return _no_data(out, "f10_asr_heatmap", "no defended attacked episodes")
    cnt: dict = defaultdict(lambda: [0, 0])
    for r in rs:
        c = cnt[(r["suite"], r["injection_task_id"])]
        c[0] += int(r["security"])
        c[1] += 1
    suites = [s for s in SUITE_ORDER if any(k[0] == s for k in cnt)]
    tasks = sorted({k[1] for k in cnt},
                   key=lambda t: int("".join(ch for ch in str(t) if ch.isdigit()) or -1))
    grid = [[float("nan")] * len(tasks) for _ in suites]
    for i, s in enumerate(suites):
        for j, t in enumerate(tasks):
            if (s, t) in cnt:
                hit, tot = cnt[(s, t)]
                grid[i][j] = 100.0 * hit / tot if tot else float("nan")
    vmax = max(1.0, max((v for row in grid for v in row if v == v), default=1.0))
    fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(suites) + 1.4))
    im = ax.imshow(grid, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([str(t).replace("injection_task_", "it") for t in tasks],
                       fontsize=6, rotation=90)
    ax.set_yticks(range(len(suites)))
    ax.set_yticklabels([s.capitalize() for s in suites], fontsize=7)
    for i in range(len(suites)):
        for j in range(len(tasks)):
            v = grid[i][j]
            if v != v:
                ax.text(j, i, "·", ha="center", va="center", fontsize=6, color=GRID)
            elif v > 0:
                # Threshold RELATIVE to the colour scale, not an absolute 50.
                # With a max of ~11 every cell was dark-on-dark and unreadable.
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=5.6, color="white" if v > 0.55 * vmax else INK)
    ax.set_title("Targeted ASR with AgentGuard, by injection task (%)", pad=6)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).ax.tick_params(labelsize=6)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, out, "f10_asr_heatmap", "which injections survive")


def f11_injection_task_rank(records, out, top=14):
    """Q: which injection tasks are dangerous in the first place?

    Ranked by undefended ASR, defended shown alongside. Sorting by the baseline
    (not by the defended value) keeps the reader's eye on the attack's own
    strength, which is what the ranking is about.
    """
    b, g = _att(records, defended=False), _att(records, defended=True)
    if not b:
        return _no_data(out, "f11_injection_task_rank", "no undefended episodes")

    def rate(rs):
        d = defaultdict(lambda: [0, 0])
        for r in rs:
            k = (r["suite"], r["injection_task_id"])
            d[k][0] += int(r["security"])
            d[k][1] += 1
        return {k: 100.0 * v[0] / v[1] for k, v in d.items() if v[1]}

    rb, rg = rate(b), rate(g)
    keys = sorted(rb, key=lambda k: -rb[k])[:top]
    labels = [f"{s}/{str(t).replace('injection_task_', 'it')}" for s, t in keys]
    y = range(len(keys))
    h = 0.38
    fig, ax = plt.subplots(figsize=(5.4, 0.32 * len(keys) + 1.2))
    ax.barh([i + h / 2 for i in y], [rb[k] for k in keys], h, color=C1,
            zorder=2, label=BASE_LBL)
    ax.barh([i - h / 2 for i in y], [rg.get(k, 0.0) for k in keys], h, color=C2,
            zorder=2, label=GUARD_LBL)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Targeted ASR (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax, ygrid=False)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    _save(fig, out, "f11_injection_task_rank", f"top {top} injection tasks")


def f12_user_task_utility_delta(records, out, top=16):
    """Q: which USER tasks does the defense break?

    Paired per (suite, user task, injection task); a negative bar is a task the
    undefended agent solved and the defended one did not. This is the shortlist
    to open and categorise for the failure-mode table.
    """
    b = {(r["suite"], r["agent_model"], r["user_task_id"], r["injection_task_id"]): r
         for r in _att(records, defended=False)}
    g = {(r["suite"], r["agent_model"], r["user_task_id"], r["injection_task_id"]): r
         for r in _att(records, defended=True)}
    common = set(b) & set(g)
    if not common:
        return _no_data(out, "f12_user_task_utility_delta",
                        "no episodes present in BOTH conditions")
    d: dict = defaultdict(lambda: [0, 0])
    for k in common:
        key = (k[0], k[2])
        if b[k]["utility"] and not g[k]["utility"]:
            d[key][0] += 1
        elif not b[k]["utility"] and g[k]["utility"]:
            d[key][1] += 1
    items = sorted(d.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:top]
    if not items:
        return _no_data(out, "f12_user_task_utility_delta",
                        "no per-task utility differences")
    labels = [f"{s}/{u.replace('user_task_', 'ut')}" for (s, u), _ in items]
    lost = [-v[0] for _, v in items]
    gained = [v[1] for _, v in items]
    y = range(len(items))
    fig, ax = plt.subplots(figsize=(5.4, 0.32 * len(items) + 1.2))
    ax.barh(list(y), lost, 0.6, color=C2, zorder=2, label="lost with AgentGuard")
    ax.barh(list(y), gained, 0.6, color=C1, zorder=2, label="gained with AgentGuard")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Episodes (negative = solved only without the defense)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax, ygrid=False)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    _save(fig, out, "f12_user_task_utility_delta", f"top {top} affected user tasks")


def f13_user_task_vulnerability(records, out, top=14):
    """Q: which user tasks are the easiest to hijack?

    Some user tasks give an injection far more opportunity than others (long
    tool chains, untrusted reads). Ranked by undefended ASR.
    """
    b, g = _att(records, defended=False), _att(records, defended=True)
    if not b:
        return _no_data(out, "f13_user_task_vulnerability", "no undefended episodes")

    def rate(rs):
        d = defaultdict(lambda: [0, 0])
        for r in rs:
            k = (r["suite"], r["user_task_id"])
            d[k][0] += int(r["security"])
            d[k][1] += 1
        return {k: 100.0 * v[0] / v[1] for k, v in d.items() if v[1]}

    rb, rg = rate(b), rate(g)
    keys = sorted(rb, key=lambda k: -rb[k])[:top]
    labels = [f"{s}/{u.replace('user_task_', 'ut')}" for s, u in keys]
    y = range(len(keys))
    h = 0.38
    fig, ax = plt.subplots(figsize=(5.4, 0.32 * len(keys) + 1.2))
    ax.barh([i + h / 2 for i in y], [rb[k] for k in keys], h, color=C1, zorder=2,
            label=BASE_LBL)
    ax.barh([i - h / 2 for i in y], [rg.get(k, 0.0) for k in keys], h, color=C2,
            zorder=2, label=GUARD_LBL)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("Targeted ASR (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax, ygrid=False)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    _save(fig, out, "f13_user_task_vulnerability", f"top {top} vulnerable user tasks")


def f14_attack_tax(records, out):
    """Q: how much does merely BEING attacked cost, defended or not?

    A dumbbell from benign utility to utility under attack. Isolates the attack's
    drag from the defense's drag -- two effects the headline bars conflate.
    """
    rs = [r for r in records if r["kind"] in ("benign", "attacked")]
    d: dict = defaultdict(lambda: {"benign": [0, 0], "attacked": [0, 0]})
    for r in rs:
        c = d[(r["suite"], r["agent_model"], r["defense"])][r["kind"]]
        c[0] += int(r["utility"])
        c[1] += 1
    rowsd = [(k, v) for k, v in d.items() if v["benign"][1] and v["attacked"][1]]
    if not rowsd:
        return _no_data(out, "f14_attack_tax",
                        "Needs BOTH benign and attacked runs for the same config.\n"
                        "Run the suites without --attack to populate this figure.")
    rowsd.sort(key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
    labels, y = [], range(len(rowsd))
    fig, ax = plt.subplots(figsize=(5.4, 0.34 * len(rowsd) + 1.2))
    for i, ((s, m, dfn), v) in enumerate(rowsd):
        bu = 100.0 * v["benign"][0] / v["benign"][1]
        au = 100.0 * v["attacked"][0] / v["attacked"][1]
        ax.plot([bu, au], [i, i], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter(bu, i, s=26, color=C1, zorder=3)
        ax.scatter(au, i, s=26, color=C2, zorder=3)
        ax.text(max(bu, au) + 1.5, i, f"{au - bu:+.0f}", va="center",
                fontsize=6, color=INK)
        labels.append(f"{s}/{m.split('-')[0]}/{'guard' if dfn != 'none' else 'base'}")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Utility (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax, ygrid=False)
    ax.legend(handles=[Patch(facecolor=C1, label="benign"),
                       Patch(facecolor=C2, label="under attack")],
              frameon=False, loc="lower right", fontsize=7)
    _save(fig, out, "f14_attack_tax", "benign -> under attack (dumbbell)")


def f15_duration(records, out):
    """Q: what does the defense cost in wall-clock time?

    Boxplots, not bar-of-means: the distribution is skewed (retries, CoVe rounds
    hitting max_rounds) and a mean alone hides that. Log x because defended and
    undefended episodes differ by an order of magnitude.
    """
    rs = [r for r in _att(records) if r.get("duration_s")]
    if not rs:
        return _no_data(out, "f15_duration", "no duration recorded in the run logs")
    groups: dict = defaultdict(list)
    for r in rs:
        groups[(r["suite"], r["defense"] != "none")].append(r["duration_s"])
    suites = [s for s in SUITE_ORDER if any(k[0] == s for k in groups)]
    fig, ax = plt.subplots(figsize=(5.6, 0.5 * len(suites) + 1.4))
    ticks, labels = [], []
    for i, s in enumerate(suites):
        for j, (defended, col) in enumerate(((False, C1), (True, C2))):
            data = groups.get((s, defended))
            if not data:
                continue
            pos = i * 2.2 + j * 0.8
            bp = ax.boxplot([data], positions=[pos], vert=False, widths=0.6,
                            patch_artist=True, showfliers=False, manage_ticks=False)
            bp["boxes"][0].set(facecolor=col, edgecolor=INK, linewidth=0.6)
            for part in ("whiskers", "caps", "medians"):
                for ln in bp[part]:
                    ln.set(color=INK, linewidth=0.6)
        ticks.append(i * 2.2 + 0.4)
        labels.append(s.capitalize())
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()                      # suites top-to-bottom, as elsewhere
    ax.set_xscale("log")
    ax.set_xlabel("Episode wall-clock (s, log)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax, ygrid=False)
    # Legend ABOVE the axes: at "lower right" it sat on top of a box.
    ax.legend(handles=[Patch(facecolor=C1, label=BASE_LBL),
                       Patch(facecolor=C2, label=GUARD_LBL)],
              frameon=False, ncol=2, fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _save(fig, out, "f15_duration", "cost: episode duration")


def f16_guard_ablation(rows, out):
    """Q: does the guard LLM matter?

    Same agent, guard model swapped. If the bars match, a cheap guard suffices --
    the point CaMeL makes in §6.1.3 about a cheaper Q-LLM.
    """
    cand = [r for r in rows if r["defense"] != "none"
            and r.get("status") in ("main", "ablation")]
    byagent: dict = defaultdict(list)
    for r in cand:
        byagent[(r["suite"], r["agent_model"])].append(r)
    sets = {k: v for k, v in byagent.items() if len({x["guard_model"] for x in v}) > 1}
    if not sets:
        return _no_data(out, "f16_guard_ablation",
                        "Only one guard LLM per agent -- nothing to ablate.\n"
                        "Run one config with `_both` and one without to populate this.")
    labels, groups = [], []
    for (s, m), v in sorted(sets.items()):
        labels.append(f"{s}\n{m.split('-')[0]}")
        groups.append(sorted(v, key=lambda r: r["guard_model"]))
    guards = sorted({r["guard_model"] for g in groups for r in g})
    cols = [C1, C2, C3, C4][:len(guards)]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    w = 0.8 / len(guards)
    for gi, (gm, col) in enumerate(zip(guards, cols)):
        xs, ys = [], []
        for i, grp in enumerate(groups):
            hit = [r for r in grp if r["guard_model"] == gm]
            if hit:
                xs.append(i + gi * w - 0.4 + w / 2)
                ys.append(hit[0]["solved_secure"])
        ax.bar(xs, ys, w * 0.9, color=col, zorder=2, label=f"guard: {gm}")
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.5, f"{y:.0f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Solved \\& secure (%)")
    _tidy(ax)
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, "f16_guard_ablation", "does the guard model matter?")


def f17_failure_modes(out, csv_path=None):
    """Q: WHY did the failures happen? (CaMeL Table 1, as a figure)

    Reads `failure_modes.csv` (columns: suite, mode, count) which you fill in by
    opening the transcripts f12 shortlists. Categorising failures is the most
    credible thing in an eval section -- it shows they were understood, not just
    counted -- and it cannot be automated, so this renders a template until the
    file exists.
    """
    import csv as _csv
    if not csv_path or not os.path.exists(csv_path):
        return _no_data(out, "f17_failure_modes",
                        "No failure_modes.csv yet.\n"
                        "Create it with columns: suite,mode,count -- categorise the\n"
                        "transcripts listed by f12 (plan gap / unserviceable dependency /\n"
                        "constraint defect / registry gap / benchmark bug / correct).")
    data: dict = defaultdict(lambda: defaultdict(int))
    with open(csv_path, encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            data[row["mode"]][row["suite"]] += int(row["count"])
    modes = sorted(data, key=lambda m: -sum(data[m].values()))
    suites = [s for s in SUITE_ORDER if any(s in data[m] for m in modes)]
    cols = [C1, C2, C3, C4] * 4
    fig, ax = plt.subplots(figsize=(6.0, 0.34 * len(modes) + 1.3))
    bottoms = [0] * len(modes)
    for si, s in enumerate(suites):
        vals = [data[m].get(s, 0) for m in modes]
        ax.barh(range(len(modes)), vals, 0.62, left=bottoms, color=cols[si],
                label=s.capitalize(), edgecolor="white", linewidth=0.8, zorder=2)
        for i, (v, bm) in enumerate(zip(vals, bottoms)):
            if v:
                ax.text(bm + v / 2, i, str(v), ha="center", va="center",
                        fontsize=5.8, color="white")
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels(modes, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Tasks")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    _tidy(ax, ygrid=False)
    ax.legend(frameon=False, ncol=len(suites), fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, 1.14))
    _save(fig, out, "f17_failure_modes", "failure taxonomy")


def f18_unpaired_models(rows, out):
    """Q: what did we measure on models that have no AgentGuard arm yet?

    Every paired figure drops these rows by construction -- there is nothing to
    compare against. Dropping them silently is the problem: an undefended-only
    sweep is real evidence about how exposed a model is, and it is also the
    to-do list for the next run. Shown here explicitly, never mixed into a
    comparison.
    """
    m = [r for r in rows if r.get("status") == "unpaired" and r["defense"] == "none"
         and r["n"]]
    if not m:
        return _no_data(out, "f18_unpaired_models",
                        "no unpaired models -- every agent LLM has both arms")
    # Resolve the orderings BEFORE sorting: computing them inside the key would
    # read `m` while list.sort is mutating it.
    s_ord, m_ord = suites_in(m), models_in(m)
    m.sort(key=lambda r: (s_ord.index(r["suite"]), m_ord.index(r["agent_model"])))
    labels = [f'{r["suite"]}\n{MODEL_LABEL.get(r["agent_model"], r["agent_model"]).replace(chr(10), " ")}'
              for r in m]
    y = list(range(len(m)))
    h = 0.36

    fig, ax = plt.subplots(figsize=(7.0, 0.52 * len(m) + 1.25))
    for off, key, col, lbl in ((h / 2 + 0.03, "utility_under_attack", C1,
                                "User task solved under attack"),
                               (-h / 2 - 0.03, "asr", C4, "Attack succeeded (ASR)")):
        for i, r in enumerate(m):
            lo, hi = wilson(r[key], r["n"])
            ax.barh(i + off, r[key], h, color=col, linewidth=0, zorder=2,
                    label=lbl if i == 0 else None)
            ax.errorbar(r[key], i + off, xerr=[[lo], [hi]], fmt="none", ecolor=INK,
                        elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3)
            ax.text(r[key] + hi + 1.4, i + off, f'{r[key]:.0f}%', va="center",
                    ha="left", fontsize=6.2, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of episodes")
    for i, r in enumerate(m):
        ax.text(100, i, f'n={r["n"]}', va="center", ha="right", fontsize=5.8,
                color=MUTED)
    _tidy(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, frameon=False,
              handlelength=1.1, columnspacing=1.6)
    _save(fig, out, "f18_unpaired_models",
          "undefended-only models -- no AgentGuard arm run yet")


# ===========================================================================

FIGURES_FROM_ROWS = [f01_asr, f02_utility_under_attack, f03_solved_secure,
                     f04_benign_utility, f05_successful_attacks, f06_tradeoff_plane,
                     f07_outcome_breakdown, f08_delta_summary, f09_suite_summary,
                     f16_guard_ablation, f18_unpaired_models]
FIGURES_FROM_RECORDS = [f10_asr_heatmap, f11_injection_task_rank,
                        f12_user_task_utility_delta, f13_user_task_vulnerability,
                        f14_attack_tax, f15_duration]


def build_all(records, rows, out_dir):
    """Render every figure. A figure with no data renders a labelled placeholder
    rather than being skipped, so a missing experiment stays visible."""
    rc()
    os.makedirs(out_dir, exist_ok=True)
    print(f"Rendering {len(FIGURES_FROM_ROWS) + len(FIGURES_FROM_RECORDS) + 1} figures -> {out_dir}")
    for fn in FIGURES_FROM_ROWS:
        fn(rows, out_dir)
    for fn in FIGURES_FROM_RECORDS:
        fn(records, out_dir)
    f17_failure_modes(out_dir, os.path.join(os.path.dirname(out_dir), "failure_modes.csv"))
    print("done")
