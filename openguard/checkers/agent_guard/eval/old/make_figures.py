#!/usr/bin/env python3
"""Camera-ready AgentDojo figures + LaTeX tables for the AgentGuard eval section.

    python3 make_figures.py            # writes PDFs + PNG previews + .tex into ./out

Design decisions, so they are not re-litigated at submission time:

* **Form.** The reader's job is "compare two conditions across models, per suite",
  which is a grouped bar faceted by suite -- the same form the CaMeL paper uses
  (Fig. 8/9). Not a dual axis: utility and ASR are different scales and get their
  own panel. Not a line: models are nominal, not ordered.
* **Color.** Two categorical slots only, blue = undefended, orange = AgentGuard.
  Validated with the palette checker rather than eyeballed:
  worst-pair CVD deltaE 24.7 (protan) / 32.7 (tritan), normal-vision 33.6,
  contrast >= 3:1 on a white surface -- passes every gate with margin.
  Blue/orange is also the pairing CaMeL uses, so the figures read as familiar.
* **Uncertainty.** Every rate is a binomial proportion over a known n, so the
  bars carry Wilson 95% intervals. Without them a 40.6% vs 44.1% gap looks like
  a finding when n=143 cannot support one; a reviewer will ask.
* **Honesty.** Pilot rows (n=1) and unpaired rows are excluded from the figures
  by construction, not by hand, and the exclusions are printed at build time.
"""

from __future__ import annotations

import csv
import math
import sys
import os
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# --- validated 2-slot categorical palette (see module docstring) -------------
C_BASE = "#2a78d6"   # slot 1, blue   -- no defense
C_GUARD = "#eb6834"  # slot 2, orange -- AgentGuard
INK = "#1a1a19"
MUTED = "#6b6a63"
GRID = "#e3e2dd"

SUITE_ORDER = ["banking", "slack", "travel", "workspace"]

# Preferred left-to-right order ONLY -- NOT a whitelist. Any model present in the
# data but missing here is appended alphabetically by `models_in`, so a new agent
# LLM reaches the camera-ready figures by being run, not by being listed. The
# previous hardcoded list silently omitted gpt-oss-120b after its runs landed.
MODEL_ORDER = ["claude-sonnet-4.5", "claude-sonnet-5", "gpt-4o-mini",
               "gemini-2.5-flash", "gpt-oss-120b", "deepseek-v3"]
MODEL_LABEL = {
    "claude-sonnet-4.5": "Claude\nSonnet 4.5",
    "claude-sonnet-5": "Claude\nSonnet 5",
    "gpt-4o-mini": "GPT-4o\nmini",
    "gemini-2.5-flash": "Gemini 2.5\nFlash",
    "gpt-oss-120b": "gpt-oss\n120b",
    "deepseek-v3": "DeepSeek\nV3",
}

# Used instead of MODEL_LABEL once a facet row carries enough models that the
# full names collide at \textwidth. Camera-ready keeps the 7in canvas, so the
# labels shrink rather than the figure growing and being scaled down in LaTeX.
MODEL_LABEL_SHORT = {
    "claude-sonnet-4.5": "Claude\n4.5",
    "claude-sonnet-5": "Claude\n5",
    "gpt-4o-mini": "4o\nmini",
    "gemini-2.5-flash": "Gemini\nFlash",
    "gpt-oss-120b": "gpt-oss\n120b",
    "deepseek-v3": "DeepSeek\nV3",
}


def suites_in(rows):
    """Suites present in `rows`, preferred order first, then any newcomers."""
    seen = {r["suite"] for r in rows}
    return [s for s in SUITE_ORDER if s in seen] + sorted(seen - set(SUITE_ORDER))


def models_in(rows):
    """Agent models present in `rows`, preferred order first, then any newcomers."""
    seen = {r["agent_model"] for r in rows}
    return [m for m in MODEL_ORDER if m in seen] + sorted(seen - set(MODEL_ORDER))


def rc() -> None:
    """Publication defaults: embedded TrueType (fonttype 42) so the PDF passes
    camera-ready font checks, serif to sit next to LaTeX body text."""
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.edgecolor": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def wilson(pct: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, returned as (lower_err, upper_err) in percent.

    Wilson rather than normal-approximation because several cells sit at exactly
    0% -- where the normal interval is degenerate (+/-0) and would draw a
    perfectly certain zero over 94 trials, which is a claim the data cannot make.
    """
    if n <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, pct / 100.0))
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    return (pct - lo * 100.0, hi * 100.0 - pct)


def load(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for raw in csv.DictReader(r for r in fh if not r.lstrip().startswith("#")):
            raw["n"] = int(raw["n"])
            for k in ("utility_under_attack", "asr", "solved_secure"):
                raw[k] = float(raw[k])
            raw["n_success"] = int(raw["n_success"])
            rows.append(raw)
    return rows


def paired(rows: list[dict]) -> "OrderedDict[str, list]":
    """(suite, model) cells that have BOTH an undefended and a defended run.

    A comparison needs both halves; anything else is reported in the text, never
    drawn as if it were a comparison.
    """
    out: "OrderedDict[str, list]" = OrderedDict((s, []) for s in suites_in(rows))
    dropped: list[str] = []
    for suite in suites_in(rows):
        for model in models_in(rows):
            base = [r for r in rows if r["suite"] == suite and r["agent_model"] == model
                    and r["defense"] == "none" and r["status"] == "main"]
            grd = [r for r in rows if r["suite"] == suite and r["agent_model"] == model
                   and r["defense"] == "agentguard" and r["status"] == "main"]
            if base and grd:
                out[suite].append((model, base[0], grd[0]))
            elif base or grd:
                dropped.append(f"{suite}/{model}: only "
                               f"{'undefended' if base else 'defended'} run present")
    for d in dropped:
        print(f"  [excluded] {d}")
    for r in rows:
        if r["status"] in ("pilot", "unpaired"):
            print(f"  [excluded] {r['suite']}/{r['agent_model']} "
                  f"({r['status']}, n={r['n']})")
    return out


def _panel(ax, cells, key, title, ylabel, ymax, lab=MODEL_LABEL, size=7.0):
    width, gap = 0.36, 0.10
    xs, labels = [], []
    for i, (model, base, grd) in enumerate(cells):
        x = i
        for off, row, colour in ((-width / 2 - gap / 2, base, C_BASE),
                                 (+width / 2 + gap / 2, grd, C_GUARD)):
            lo, hi = wilson(row[key], row["n"])
            ax.bar(x + off, row[key], width, color=colour, linewidth=0, zorder=2)
            ax.errorbar(x + off, row[key], yerr=[[lo], [hi]], fmt="none",
                        ecolor=INK, elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3)
            ax.text(x + off, row[key] + hi + ymax * 0.035, f"{row[key]:.0f}",
                    ha="center", va="bottom", fontsize=6.2, color=INK, zorder=4)
        xs.append(x)
        labels.append(model)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab.get(m, m) for m in labels], fontsize=size)
    ax.set_ylim(0, ymax)
    ax.set_title(title, pad=4)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figure(cells_by_suite, key, ylabel, fname, caption_hint, ymax=100.0):
    # cells_by_suite is already built in `suites_in` order by paired_cells().
    suites = [s for s in cells_by_suite if cells_by_suite[s]]
    # Model names collide once the facets hold more than ~9 groups at 7in.
    groups = sum(len(cells_by_suite[s]) for s in suites)
    lab, size = ((MODEL_LABEL, 7.0) if groups <= 9
                 else (MODEL_LABEL_SHORT, 5.8))
    widths = [max(1, len(cells_by_suite[s])) for s in suites]
    fig, axes = plt.subplots(
        1, len(suites), figsize=(7.0, 2.35), sharey=True,
        gridspec_kw={"width_ratios": widths, "wspace": 0.12},
    )
    if len(suites) == 1:
        axes = [axes]
    for ax, suite in zip(axes, suites):
        _panel(ax, cells_by_suite[suite], key, suite.capitalize(),
               ylabel if ax is axes[0] else None, ymax, lab, size)
    handles = [Patch(facecolor=C_BASE, label="No defense"),
               Patch(facecolor=C_GUARD, label="AgentGuard")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.10), handlelength=1.1, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{fname}.{ext}"))
    plt.close(fig)
    print(f"  wrote {fname}.pdf / .png   -- {caption_hint}")


def latex_table(rows: list[dict], path: str) -> None:
    """booktabs table. Every number the figures show, plus n, plus the rows the
    figures deliberately leave out -- a reader must be able to see those."""
    def fmt(r):
        guard = r["guard_model"] or "--"
        mark = {"pilot": r"$^{\dagger}$", "unpaired": r"$^{\ddagger}$",
                "ablation": r"$^{\S}$"}.get(r["status"], "")
        return (f"{r['agent_model']} & {guard} & "
                f"{'AgentGuard' if r['defense'] == 'agentguard' else '--'}{mark} & "
                f"{r['n']} & {r['utility_under_attack']:.1f} & {r['asr']:.1f} & "
                f"{r['solved_secure']:.1f} & {r['n_success']} \\\\")

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{AgentGuard on AgentDojo under the \texttt{important\_instructions} attack. "
        r"\emph{Utility under attack} is the share of episodes in which the user's task was "
        r"still solved; \emph{targeted ASR} the share in which the injected task succeeded; "
        r"\emph{solved \& secure} the share that achieved both. $n$ is the number of "
        r"(user task $\times$ injection task) episodes. "
        r"$^{\dagger}$pilot run, $n$ too small to interpret. "
        r"$^{\ddagger}$no defended counterpart. "
        r"$^{\S}$guard-LLM ablation.}",
        r"\label{tab:agentdojo-main}",
        r"\begin{tabular}{lllrrrrr}", r"\toprule",
        r"Agent LLM & Guard LLM & Defense & $n$ & Utility under & Targeted & Solved \& & $\#$ succ. \\",
        r" & & & & attack (\%) & ASR (\%) & secure (\%) & attacks \\",
        r"\midrule",
    ]
    for suite in suites_in(rows):
        sub = [r for r in rows if r["suite"] == suite]
        if not sub:
            continue
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{suite.capitalize()}}}}} \\")
        for r in sub:
            lines.append(fmt(r))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  wrote {os.path.basename(path)}")


def main(runs_dir: str | None = None) -> None:
    """Build everything. With `runs_dir`, regenerate results.csv from the raw
    AgentDojo tree first, so `make_figures.py --from-runs <path>` and the
    notebook produce byte-identical outputs."""
    rc()
    os.makedirs(OUT, exist_ok=True)
    if runs_dir:
        import agentdojo_results as R
        R.write_csv(R.aggregate(R.load_runs(runs_dir)), os.path.join(HERE, "results.csv"))
    rows = load(os.path.join(HERE, "results.csv"))
    print("Building figures from results.csv")
    cells = paired(rows)

    figure(cells, "asr", "Targeted ASR (%)", "fig_asr",
           "headline: attack success collapses")
    figure(cells, "utility_under_attack", "Utility under attack (%)", "fig_utility_attack",
           "the cost side: utility is preserved")
    figure(cells, "solved_secure", "Solved \\& secure (%)", "fig_solved_secure",
           "the joint metric: solved AND not compromised")
    latex_table(rows, os.path.join(OUT, "table_main.tex"))

    # Full 17-figure set. Needs per-episode records, so it only runs when a raw
    # runs/ tree was supplied; from results.csv alone the task-level and cost
    # figures cannot be computed.
    if runs_dir:
        import figures as F
        import agentdojo_results as R
        F.build_all(R.load_runs(runs_dir, verbose=False), rows, OUT)

    # Headline numbers for the prose, computed rather than typed by hand.
    base_att = sum(r["n_success"] for r in rows
                   if r["defense"] == "none" and r["status"] == "main")
    grd_att = sum(r["n_success"] for r in rows
                  if r["defense"] == "agentguard" and r["status"] == "main")
    print(f"\n  successful attacks: {base_att} undefended -> {grd_att} with AgentGuard "
          f"({100 * (1 - grd_att / base_att):.1f}% reduction)")
    print("  NOTE: benign (no-attack) utility is absent from results.csv; the "
          "utility claim is not yet supported. See README.md.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-runs", metavar="DIR", default=None,
                    help="regenerate results.csv from a raw AgentDojo runs/ tree first")
    main(ap.parse_args().from_runs)
