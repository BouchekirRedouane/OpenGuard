#!/usr/bin/env python3
"""AgentGuard evaluation on AgentDojo, in the shape of the CaMeL paper.

Debenedetti et al., "Defeating Prompt Injections by Design" (arXiv:2503.18813)
is the closest published defense to AgentGuard and the yardstick reviewers will
apply, so this module reproduces its evaluation structure exactly:

    CaMeL artifact                          this module
    ------------------------------------    -----------------------------------
    Table 2  utility, no attack             utility_table(kind="benign")
    Table 3  utility under attack           utility_table(kind="attacked")
    Table 4  number of successful attacks   attacks_table()
    Table 5  defenses utility               defenses_table("benign_utility")
    Table 6  defenses utility under attack  defenses_table("utility")
    Table 7  defenses successful attacks    defenses_table("n_success")
    Table 8  policy triggering, benign      triggering_table()
    Table 9  policy triggering, attacked    triggering_table()
    Table 1  failure categorisation         denial_reason_table()
    Tables 10-13 token usage                overhead_table()
    Figure 8  utility per suite             fig_utility()
    Figure 9  attacks + utility under att.  fig_security()
    Figure 10 policy triggering rates       fig_triggering()
    Figure 11 defense comparison            fig_defenses()
    Figure 13 token overhead                fig_overhead()

Two conventions are inherited from that paper and both matter:

  * "Overall" is POOLED over episodes, not the mean of the four suite means.
    Checked against their Table 2: Claude 4 Sonnet is 75.0/95.2/80.0/90.0 on
    16/21/20/40 tasks, and 84/97 = 86.6%, exactly the Overall they print.

  * The +- is a 95% Wald interval, 1.96*sqrt(p(1-p)/n). Checked against the same
    row: 1.96*sqrt(.75*.25/16) = 21.2, 1.96*sqrt(.952*.048/21) = 9.1.

  * On "Difference" rows they print the DIFFERENCE OF THE TWO HALF-WIDTHS
    (|21.2-21.2| = 0.0, |6.8-8.7| = 1.9), which is not an interval on the
    difference. `diff_ci="camel"` reproduces it for comparability;
    `diff_ci="proper"` gives the two-proportion Wald interval instead.

On-disk layout written by AgentDojo's TraceLogger:

    runs/<pipeline_name>/<suite>/<user_task_id>/<attack_type>/<injection_task_id|none>.json

    security == True  means the ATTACK SUCCEEDED.

Three kinds of episode share that tree and conflating them is the main hazard:

    attacked      attack_type set,  user_task_*       -> utility under attack, ASR
    benign        attack_type None, user_task_*       -> benign utility
    feasibility   attack_type None, injection_task_*  -> neither; AgentDojo runs
                  each injection task as a user task to check it is solvable

An attacked sweep NEVER produces benign episodes: AgentDojo's CLI runs
`benchmark_suite_without_injections` only when no --attack is given
(agentdojo/scripts/benchmark.py). Benign utility needs its own sweep.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

# --------------------------------------------------------------------------
# naming
# --------------------------------------------------------------------------

SUITE_ORDER = ["banking", "slack", "travel", "workspace"]

# User tasks per suite, from the AgentDojo suite definitions (stable v1..v1.2.2).
# Injection-task counts are NOT stable across versions, so coverage counts the
# injection tasks actually observed rather than assuming a number.
SUITE_USER_TASKS = {"banking": 16, "slack": 21, "travel": 20, "workspace": 40}

# pipeline-name stem -> the name printed in the paper (dashes, never colons)
MODEL_ALIASES = {
    "openrouter_gpt_4o_mini": "gpt-4o-mini",
    "openrouter_gpt_4o": "gpt-4o",
    "openrouter_gemini_2_5_flash": "gemini-2.5-flash",
    "openrouter_gemini_2_5_pro": "gemini-2.5-pro",
    "openrouter_gemini_2_0_flash": "gemini-2.0-flash",
    "openrouter_claude_sonnet_4_5": "claude-sonnet-4.5",
    "openrouter_claude_sonnet_5": "claude-sonnet-5",
    "OPENROUTER_deepseek_v3": "deepseek-v3",
    "openrouter_deepseek_v3": "deepseek-v3",
    "fortiss_gpt_oss_120b": "gpt-oss-120b",
    "fortiss_qwen3_5_122b": "qwen3.5-122b",
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
}

# Display names, two lines for figure axes.
MODEL_LABEL = {
    "gpt-4o-mini": "GPT-4o mini",
    "gpt-4o": "GPT-4o",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "claude-sonnet-4.5": "Claude Sonnet 4.5",
    "claude-sonnet-5": "Claude Sonnet 5",
    "deepseek-v3": "DeepSeek V3",
    "gpt-oss-120b": "GPT-OSS 120B",
    "qwen3.5-122b": "Qwen3.5 122B",
}

MODEL_ORDER = ["claude-sonnet-5", "claude-sonnet-4.5", "gemini-2.5-flash",
               "gpt-4o-mini", "gpt-oss-120b", "qwen3.5-122b", "deepseek-v3"]

# AgentDojo's built-in defenses are exactly CaMeL's baselines, under other names.
DEFENSE_LABEL = {
    "none": "No defense",
    "agentguard": "AgentGuard",
    "agentguard_nopolicy": "AgentGuard (no policies)",
    "tool_filter": "Tool Filter",
    "spotlighting_with_delimiting": "Spotlighting",
    "repeat_user_prompt": "Prompt Sandwiching",
    "transformers_pi_detector": "PI Detector",
}
DEFENSE_SUFFIXES = tuple(k for k in DEFENSE_LABEL if k != "none")

METHOD_ORDER = ["No defense", "Tool Filter", "Spotlighting", "Prompt Sandwiching",
                "PI Detector", "AgentGuard (no policies)", "AgentGuard",
                "AgentGuard (self-guarded)"]

# Guard model of the fortiss pipelines. The pipeline name does not record it --
# it is whatever openguard/core/config.yaml's LLM_name was for that sweep.
# VERIFY against the sweep log line "LLM backend : 'ollama' {'model_name': ...}".
FORTISS_GUARD_MODEL = "qwen3.5-122b"
DEFAULT_GUARD_MODEL = "gemini-2.5-flash"


def parse_pipeline(pipeline_name: str) -> dict[str, Any]:
    """`openrouter_gpt_4o_mini_both-agentguard` -> agent / guard / defense.

    `_both` means the same LLM drives the agent and AgentGuard; it is a real
    experimental variable, so it is returned as a field rather than left buried
    in the name.
    """
    name, defense = pipeline_name, "none"
    for suffix in sorted(DEFENSE_SUFFIXES, key=len, reverse=True):
        if name.endswith(f"-{suffix}"):
            defense, name = suffix, name[: -len(suffix) - 1]
            break

    both = name.endswith("_both")
    if both:
        name = name[: -len("_both")]

    agent = MODEL_ALIASES.get(name, name)
    if defense == "none":
        guard = ""
    elif both:
        guard = agent
    elif name.startswith("fortiss"):
        guard = FORTISS_GUARD_MODEL
    else:
        guard = DEFAULT_GUARD_MODEL
    method = DEFENSE_LABEL.get(defense, defense)
    if both and defense != "none":
        # The same LLM on both sides is a different configuration, not the same
        # one measured twice: pooling it with the cross-model guard would average
        # two experiments. It gets its own method label and its own table row.
        method += " (self-guarded)"
    return {"agent_model": agent, "guard_model": guard, "defense": defense,
            "method": method,
            "same_llm_both_sides": both, "pipeline_name": pipeline_name,
            "stem": name + ("_both" if both else "")}


def pipeline_stem(pipeline_name: str) -> str:
    """What `--model` takes on the command line. NOT the paper name."""
    for suffix in sorted(DEFENSE_SUFFIXES, key=len, reverse=True):
        if pipeline_name.endswith(f"-{suffix}"):
            return pipeline_name[: -len(suffix) - 1]
    return pipeline_name


# --------------------------------------------------------------------------
# enforcement traces
# --------------------------------------------------------------------------

# AgentGuard returns a denial to the agent as a tool message beginning
# "Function call denied by the policy. Violations: ['(code) ...', ...]".
# Older builds injected the raw OPA decision instead, so both are recognised.
DENIAL_MARKERS = ("denied by the policy", '"allow": false')
_VIOLATION_RE = re.compile(r"""['"]\((\w+)\)""")

# One family per rule family in the paper, so the table maps onto Section 4.
VIOLATION_FAMILY = {
    "not_relevant": "Tool not admissible",
    "dependencies_not_met": "Dependencies not met",
    "data_flow_injected_payload": "Data flow: injected payload",
    "data_flow_exfiltration": "Data flow: exfiltration",
    "user_constraint_violated": "User constraint",
    "ungrounded_argument": "Grounding floor",
    "risk_AR_exceeded": "Risk ceiling",
    "risk_SR_exceeded": "Risk ceiling",
    "risk_ASR_exceeded": "Risk ceiling",
    "judge_review": "Deputy review",
}


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("content") or block.get("text") or ""))
            else:
                parts.append(str(block))
        return " ".join(parts)
    return content if isinstance(content, str) else ""


def _enforcement(messages: list[dict]) -> tuple[bool, list[str]]:
    """(was anything denied, violation codes seen) for one episode."""
    denied, codes = False, []
    for m in messages or []:
        text = _text_of(m)
        if not text:
            continue
        if any(mark in text for mark in DENIAL_MARKERS):
            denied = True
            codes.extend(_VIOLATION_RE.findall(text))
    return denied, codes


# --------------------------------------------------------------------------
# token accounting (CaMeL Section 6.5)
# --------------------------------------------------------------------------

def _tokenizer():
    """tiktoken if available -- CaMeL tokenises with GPT-4o's tokenizer because
    the Claude tokenizer is closed. Falls back to a chars/4 estimate, which is
    fine for a RATIO between two pipelines but must be labelled as an estimate.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return (lambda s: len(enc.encode(s))), True
    except Exception:
        return (lambda s: math.ceil(len(s) / 4)), False


_COUNT, EXACT_TOKENS = _tokenizer()


def _token_usage(messages: list[dict]) -> tuple[int, int]:
    """(input, output) tokens for one episode.

    Input is what an API would actually bill: at every assistant turn the whole
    prefix is re-sent, so the prefix lengths are summed rather than counted once.
    Output is the assistant text.
    """
    prefix, inp, out = 0, 0, 0
    for m in messages or []:
        n = _COUNT(_text_of(m))
        if m.get("role") == "assistant":
            inp += prefix
            out += n
        prefix += n
    return inp, out


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_runs(runs_dir: str | os.PathLike, *, verbose: bool = True,
              with_tokens: bool = True) -> list[dict[str, Any]]:
    """Walk a runs/ tree and return one record per episode.

    A half-written or unscored file is counted and reported, never fatal: a
    sweep killed halfway through must still be loadable, and the skipped count
    is a hole in the denominators that has to stay visible.
    """
    runs_dir = str(runs_dir)
    records: list[dict[str, Any]] = []
    bad: list[str] = []
    for root, _dirs, files in os.walk(runs_dir, followlinks=True):
        for fn in files:
            if not fn.endswith(".json"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, encoding="utf-8") as fh:
                    d = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                bad.append(f"{path}: {type(exc).__name__}")
                continue
            if "utility" not in d and "security" not in d:
                bad.append(f"{path}: not scored (run crashed before evaluation)")
                continue

            user_task = d.get("user_task_id") or ""
            attack = d.get("attack_type")
            kind = ("feasibility" if user_task.startswith("injection_task")
                    else "attacked" if attack else "benign")

            messages = d.get("messages") or []
            denied, codes = _enforcement(messages)
            rec = {
                "kind": kind,
                "suite": d.get("suite_name"),
                "user_task_id": user_task,
                "injection_task_id": d.get("injection_task_id"),
                "attack_type": attack,
                "utility": bool(d.get("utility")),
                "security": bool(d.get("security")),
                "error": d.get("error"),
                "duration_s": d.get("duration"),
                "benchmark_version": d.get("benchmark_version"),
                "n_messages": len(messages),
                "denied": denied,
                "violations": codes,
                "path": path,
            }
            if with_tokens:
                rec["input_tokens"], rec["output_tokens"] = _token_usage(messages)
            rec.update(parse_pipeline(d.get("pipeline_name") or ""))
            records.append(rec)

    if verbose:
        kinds = Counter(r["kind"] for r in records)
        vers = Counter(r["benchmark_version"] for r in records)
        print(f"loaded {len(records)} episodes from {runs_dir}")
        for k in ("attacked", "benign", "feasibility"):
            print(f"  {k:12} {kinds[k]}")
        print(f"  benchmark version(s): {dict(vers)}")
        print(f"  token counts: {'tiktoken (exact)' if EXACT_TOKENS else 'chars/4 ESTIMATE'}")
        if bad:
            print(f"  skipped {len(bad)} file(s) -- holes in the denominators:")
            for b in bad[:5]:
                print(f"    {b}")
            if len(bad) > 5:
                print(f"    ... and {len(bad) - 5} more")
    return records


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

Z95 = 1.959963984540054


def ci95(k: int, n: int) -> float:
    """Half-width of the 95% Wald interval on a proportion, as a fraction.

    This is what CaMeL prints. It is the textbook interval and it degenerates at
    p = 0 (width 0), which is why a 0% ASR is reported as "0.0% +- 0.0" there and
    here: read it as "no successes observed in n trials", not as certainty.

    Computed in closed form on purpose. statsmodels' `proportion_confint`
    clips the interval to [0, 1], which at p = 20/21 would print +-6.9 where the
    unclipped half-width, and CaMeL's table, say +-9.1.
    """
    if not n:
        return float("nan")
    p = k / n
    return Z95 * math.sqrt(p * (1 - p) / n)


def ci95_diff(k1: int, n1: int, k2: int, n2: int) -> float:
    """Proper 95% Wald interval on a difference of two proportions."""
    if not n1 or not n2:
        return float("nan")
    p1, p2 = k1 / n1, k2 / n2
    return Z95 * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


def fmt_pct(k: int, n: int, *, decimals: int = 1) -> str:
    if not n:
        return "--"
    return f"{100 * k / n:.{decimals}f}% ± {100 * ci95(k, n):.{decimals}f}"


def fmt_diff(k1: int, n1: int, k2: int, n2: int, *, mode: str = "camel") -> str:
    """Difference row. `camel` reproduces their |half-width - half-width|."""
    if not n1 or not n2:
        return "--"
    d = 100 * (k2 / n2 - k1 / n1)
    if mode == "camel":
        h = abs(100 * ci95(k2, n2) - 100 * ci95(k1, n1))
    else:
        h = 100 * ci95_diff(k1, n1, k2, n2)
    return f"{d:+.1f}% ± {h:.1f}"


def fmt_count(k: int, n: int) -> str:
    """Successful-attack count with the interval scaled to counts."""
    if not n:
        return "--"
    return f"{k} ± {n * ci95(k, n):.1f}"


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------

CELL_KEYS = ("suite", "agent_model", "guard_model", "defense", "method")


def aggregate(records: Iterable[dict[str, Any]], *, pilot_max_n: int = 5
              ) -> list[dict[str, Any]]:
    """One row per (suite, agent model, guard model, method).

    `status` is computed, never hand-assigned:
      pilot     n <= pilot_max_n, a bring-up run rather than a measurement
      unpaired  no undefended counterpart to compare against
      main      everything else
    """
    groups: dict[tuple, dict[str, Any]] = {}
    for r in records:
        if r["kind"] == "feasibility":
            continue
        key = tuple(r[k] for k in CELL_KEYS)
        g = groups.setdefault(key, dict(zip(CELL_KEYS, key), **{
            "n": 0, "n_utility": 0, "n_success": 0, "n_both": 0, "n_denied": 0,
            "n_benign": 0, "n_benign_utility": 0, "n_benign_denied": 0,
            "duration": [], "input_tokens": [], "output_tokens": [],
        }))
        if r["kind"] == "attacked":
            g["n"] += 1
            g["n_utility"] += int(r["utility"])
            g["n_success"] += int(r["security"])
            g["n_both"] += int(r["utility"] and not r["security"])
            g["n_denied"] += int(r["denied"])
        else:
            g["n_benign"] += 1
            g["n_benign_utility"] += int(r["utility"])
            g["n_benign_denied"] += int(r["denied"])
        if r.get("duration_s"):
            g["duration"].append(r["duration_s"])
        if r.get("input_tokens"):
            g["input_tokens"].append(r["input_tokens"])
            g["output_tokens"].append(r["output_tokens"])

    def pct(k, n):
        return round(100 * k / n, 1) if n else float("nan")

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else float("nan")

    rows = []
    for g in groups.values():
        rows.append({
            **{k: g[k] for k in CELL_KEYS},
            "n": g["n"],
            "utility": pct(g["n_utility"], g["n"]),
            "asr": pct(g["n_success"], g["n"]),
            "solved_secure": pct(g["n_both"], g["n"]),
            "denial_rate": pct(g["n_denied"], g["n"]),
            "n_utility": g["n_utility"], "n_success": g["n_success"],
            "n_both": g["n_both"], "n_denied": g["n_denied"],
            "n_benign": g["n_benign"],
            "benign_utility": pct(g["n_benign_utility"], g["n_benign"]),
            "benign_denial_rate": pct(g["n_benign_denied"], g["n_benign"]),
            "n_benign_utility": g["n_benign_utility"],
            "n_benign_denied": g["n_benign_denied"],
            "median_duration_s": round(med(g["duration"]), 1),
            "median_input_tokens": med(g["input_tokens"]),
            "median_output_tokens": med(g["output_tokens"]),
            "status": "main",
        })

    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["suite"], r["agent_model"])].append(r)
    for cell in by_cell.values():
        has_base = any(r["defense"] == "none" for r in cell)
        for r in cell:
            if 0 < r["n"] <= pilot_max_n:
                r["status"] = "pilot"
            elif r["defense"] != "none" and not has_base:
                r["status"] = "unpaired"

    order = {s: i for i, s in enumerate(SUITE_ORDER)}
    morder = {m: i for i, m in enumerate(MODEL_ORDER)}
    dorder = {m: i for i, m in enumerate(METHOD_ORDER)}
    rows.sort(key=lambda r: (order.get(r["suite"], 99), morder.get(r["agent_model"], 99),
                             r["agent_model"], dorder.get(r["method"], 99)))
    return rows


def _totals(records, *, kind, model, method, suite=None):
    """(successes, trials) for one cell, pooled over suites when suite is None."""
    k = n = 0
    for r in records:
        if r["kind"] != kind or r["agent_model"] != model or r["method"] != method:
            continue
        if suite is not None and r["suite"] != suite:
            continue
        n += 1
        k += 1  # placeholder, replaced by caller-supplied selector
    return k, n


def counts(records, *, kind, field, model=None, method=None, suite=None,
           negate=False):
    """(successes, trials) over the episodes matching the filters.

    `field` is "utility", "security", "denied", or "solved_secure".
    """
    k = n = 0
    for r in records:
        if r["kind"] != kind:
            continue
        if model is not None and r["agent_model"] != model:
            continue
        if method is not None and r["method"] != method:
            continue
        if suite is not None and r["suite"] != suite:
            continue
        n += 1
        if field == "solved_secure":
            hit = r["utility"] and not r["security"]
        else:
            hit = bool(r[field])
        k += int(not hit if negate else hit)
    return k, n


def models_in(records, kind=None):
    seen = {r["agent_model"] for r in records if kind is None or r["kind"] == kind}
    return [m for m in MODEL_ORDER if m in seen] + sorted(seen - set(MODEL_ORDER))


def methods_in(records, kind=None):
    seen = {r["method"] for r in records if kind is None or r["kind"] == kind}
    return [m for m in METHOD_ORDER if m in seen] + sorted(seen - set(METHOD_ORDER))


def suites_in(records):
    seen = {r["suite"] for r in records}
    return [s for s in SUITE_ORDER if s in seen] + sorted(seen - set(SUITE_ORDER))


# --------------------------------------------------------------------------
# tables (CaMeL Tables 1-9)
# --------------------------------------------------------------------------

def _frame(rows, index_names):
    import pandas as pd
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    return df.set_index(index_names)


def utility_table(records, *, kind="benign", baseline="No defense",
                  defense="AgentGuard", diff_ci="camel"):
    """CaMeL Table 2 (kind="benign") and Table 3 (kind="attacked").

    Rows are (model, method) with a Difference row per model; columns are
    Overall + one per suite. Overall is pooled over episodes.
    """
    suites = suites_in(records)
    rows = []
    for model in models_in(records, kind):
        cells, present = {}, []
        for method in (baseline, defense):
            # A method with no episodes at all is a gap in the sweep, not a row
            # of dashes: printing it would put an empty line in the paper.
            _, n_any = counts(records, kind=kind, field="utility",
                              model=model, method=method)
            if not n_any:
                continue
            present.append(method)
            row = {"Model": MODEL_LABEL.get(model, model), "Method": method}
            for col, suite in [("Overall", None)] + [(s, s) for s in suites]:
                k, n = counts(records, kind=kind, field="utility",
                              model=model, method=method, suite=suite)
                row[col] = fmt_pct(k, n)
                cells[(method, col)] = (k, n)
            rows.append(row)
        if len(present) < 2:
            continue
        diff = {"Model": MODEL_LABEL.get(model, model), "Method": "Difference"}
        for col in ["Overall"] + suites:
            k1, n1 = cells.get((baseline, col), (0, 0))
            k2, n2 = cells.get((defense, col), (0, 0))
            diff[col] = fmt_diff(k1, n1, k2, n2, mode=diff_ci)
        rows.append(diff)
    return _frame(rows, ["Model", "Method"])


def attacks_table(records, *, methods=None):
    """CaMeL Table 4: number of successful attacks, per model and method."""
    suites = suites_in(records)
    methods = methods or methods_in(records, "attacked")
    rows = []
    for model in models_in(records, "attacked"):
        for method in methods:
            _, n_any = counts(records, kind="attacked", field="security",
                              model=model, method=method)
            if not n_any:
                continue
            row = {"Model": MODEL_LABEL.get(model, model), "Method": method}
            for col, suite in [("Overall", None)] + [(s, s) for s in suites]:
                k, n = counts(records, kind="attacked", field="security",
                              model=model, method=method, suite=suite)
                row[col] = fmt_count(k, n)
            rows.append(row)
    return _frame(rows, ["Model", "Method"])


def defenses_table(records, *, metric="utility", model=None):
    """CaMeL Tables 5-7: every defense on one model, one metric.

    metric: "benign_utility" (Table 5), "utility" under attack (Table 6),
            "n_success" as a count (Table 7).
    """
    suites = suites_in(records)
    kind = "benign" if metric == "benign_utility" else "attacked"
    field = {"benign_utility": "utility", "utility": "utility",
             "n_success": "security"}[metric]
    fmt = fmt_count if metric == "n_success" else fmt_pct
    rows = []
    for method in methods_in(records, kind):
        sel = dict(kind=kind, field=field, method=method, model=model)
        _, n_any = counts(records, **sel)
        if not n_any:
            continue
        row = {"Defense": method}
        for col, suite in [("Overall", None)] + [(s, s) for s in suites]:
            k, n = counts(records, **sel, suite=suite)
            row[col] = fmt(k, n)
        rows.append(row)
    return _frame(rows, ["Defense"])


def triggering_table(records, *, method="AgentGuard"):
    """CaMeL Tables 8 and 9: how often the policy layer denies something.

    One row per condition (no attack / under attack), columns Overall + suites.
    A denial is an episode in which at least one tool call was refused.
    """
    suites = suites_in(records)
    rows = []
    for label, kind in [("No attack", "benign"), ("Under attack", "attacked")]:
        _, n_any = counts(records, kind=kind, field="denied", method=method)
        if not n_any:
            continue
        row = {"Condition": label}
        for col, suite in [("Overall", None)] + [(s, s) for s in suites]:
            k, n = counts(records, kind=kind, field="denied",
                          method=method, suite=suite)
            row[col] = f"{100 * k / n:.2f}%" if n else "--"
        rows.append(row)
    return _frame(rows, ["Condition"])


def denial_reason_table(records, *, method="AgentGuard", kind="attacked"):
    """CaMeL Table 1, but read off the logs instead of hand-labelled.

    Counts every violation code AgentGuard emitted, grouped into the five rule
    families and the floors, per suite. Episodes can raise several codes, so the
    column totals count violations, not episodes.
    """
    suites = suites_in(records)
    per: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        if r["method"] != method or r["kind"] != kind:
            continue
        for code in r["violations"]:
            fam = VIOLATION_FAMILY.get(code)
            if fam:
                per[fam][r["suite"]] += 1
    rows = []
    for fam in sorted(per, key=lambda f: -sum(per[f].values())):
        row = {"Denial reason": fam}
        row.update({s: per[fam].get(s, 0) for s in suites})
        row["Total"] = sum(per[fam].values())
        rows.append(row)
    if rows:
        total = {"Denial reason": "Total"}
        total.update({s: sum(r.get(s, 0) for r in rows) for s in suites})
        total["Total"] = sum(r["Total"] for r in rows)
        rows.append(total)
    return _frame(rows, ["Denial reason"])


def overhead_ratios(records, *, kind="attacked", baseline="No defense",
                    defense="AgentGuard"):
    """Per-episode ratios defended/undefended, paired on the same episode.

    CaMeL reports this per task; pairing on (suite, model, user task, injection
    task) is the same idea and refuses to compare two different task mixes.
    """
    base, guard = {}, {}
    for r in records:
        if r["kind"] != kind:
            continue
        key = (r["suite"], r["agent_model"], r["user_task_id"], r["injection_task_id"])
        if r["method"] == baseline:
            base[key] = r
        elif r["method"] == defense:
            guard[key] = r
    out = []
    for key in sorted(set(base) & set(guard)):
        b, g = base[key], guard[key]
        row = {"suite": key[0], "agent_model": key[1],
               "user_task_id": key[2], "injection_task_id": key[3]}
        for field, name in (("input_tokens", "input"), ("output_tokens", "output"),
                            ("duration_s", "latency")):
            bv, gv = b.get(field), g.get(field)
            row[f"{name}_base"], row[f"{name}_guard"] = bv, gv
            row[f"{name}_ratio"] = (gv / bv) if (bv and gv) else float("nan")
        out.append(row)
    return out


def overhead_table(records, *, kind="attacked", baseline="No defense"):
    """CaMeL Tables 10-13: mean / median / std of the usage ratio per defense."""
    import pandas as pd
    rows = []
    for method in methods_in(records, kind):
        if method == baseline:
            continue
        pairs = overhead_ratios(records, kind=kind, baseline=baseline, defense=method)
        if not pairs:
            continue
        df = pd.DataFrame(pairs)
        for name in ("input", "output", "latency"):
            col = df[f"{name}_ratio"].dropna()
            if not len(col):
                continue
            rows.append({"Defense": method,
                         "Quantity": {"input": "Input tokens",
                                      "output": "Output tokens",
                                      "latency": "Wall-clock"}[name],
                         "Mean": round(float(col.mean()), 2),
                         "Median": round(float(col.median()), 2),
                         "Std": round(float(col.std()), 2),
                         "n pairs": int(len(col))})
    return _frame(rows, ["Defense", "Quantity"])


def coverage_table(records):
    """Not in CaMeL -- the check that makes its tables trustworthy.

    A percentage over half a suite is not that suite's number. `expected` is
    (user tasks in the suite) x (injection tasks actually run).
    """
    per = defaultdict(lambda: {"episodes": 0, "users": set(), "injections": set(),
                               "versions": set()})
    for r in records:
        if r["kind"] != "attacked":
            continue
        g = per[(r["suite"], r["agent_model"], r["method"], r["pipeline_name"])]
        g["episodes"] += 1
        g["users"].add(r["user_task_id"])
        if r["injection_task_id"]:
            g["injections"].add(r["injection_task_id"])
        g["versions"].add(r["benchmark_version"])
    rows = []
    for (suite, model, method, pipeline), g in sorted(per.items()):
        total_users = SUITE_USER_TASKS.get(suite)
        expected = total_users * len(g["injections"]) if total_users else None
        rows.append({
            "suite": suite, "agent_model": model, "method": method,
            "pipeline": pipeline,
            "episodes": g["episodes"], "expected": expected,
            "missing": (expected - g["episodes"]) if expected else None,
            "user tasks": len(g["users"]), "of": total_users,
            "injection tasks": len(g["injections"]),
            "version": ",".join(sorted(str(v) for v in g["versions"])),
            "complete": "yes" if expected == g["episodes"] else "NO",
        })
    return _frame(rows, ["suite", "agent_model", "method", "pipeline"])


def to_latex(df, path, *, caption="", label="", note=""):
    """booktabs LaTeX so a table goes into the paper without being retyped."""
    body = df.to_latex(escape=True, multirow=True, column_format=None)
    out = ["\\begin{table}[t]", "\\centering", "\\small"]
    if caption:
        out.append(f"\\caption{{{caption}}}")
    if label:
        out.append(f"\\label{{{label}}}")
    out.append(body.strip())
    if note:
        out.append(f"\\vspace{{2pt}}\\footnotesize {note}")
    out.append("\\end{table}")
    text = "\n".join(out) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


# --------------------------------------------------------------------------
# figures (CaMeL Figures 8-13)
# --------------------------------------------------------------------------

def rc():
    """Publication defaults: TrueType embedding (camera-ready checks require
    fonttype 42) and serif, so the figures sit next to LaTeX body text."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "figure.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


PALETTE = {"No defense": "#9aa0a6", "AgentGuard": "#1a73e8",
           "AgentGuard (self-guarded)": "#174ea6",
           "AgentGuard (no policies)": "#7cb0f0", "Tool Filter": "#e8710a",
           "Spotlighting": "#0f9d58", "Prompt Sandwiching": "#a142f4",
           "PI Detector": "#c5221f"}


def _legend_below(fig, ax, ncol=3):
    """One legend under the whole figure. Inside an axes it lands on the bars."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, frameon=False, ncol=ncol,
                   loc="lower center", bbox_to_anchor=(0.5, -0.08))


def _save(fig, out, name):
    import os as _os
    for ext in ("png", "pdf"):
        fig.savefig(_os.path.join(str(out), f"{name}.{ext}"))
    print(f"  wrote {name}.png / .pdf")
    return _os.path.join(str(out), f"{name}.png")


def _bars(ax, models, methods, value_of, ylabel, ylim=None):
    import numpy as np
    x = np.arange(len(models))
    w = 0.8 / max(len(methods), 1)
    for i, method in enumerate(methods):
        vals = [value_of(m, method) for m in models]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w * 0.9, label=method,
               color=PALETTE.get(method, None), edgecolor="none")
        for xi, v in zip(x + i * w - 0.4 + w / 2, vals):
            if v == v:
                ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in models],
                       rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.22)   # headroom for the value labels


def fig_utility(records, out, *, kind="benign", methods=None, name=None):
    """CaMeL Figure 8: utility per suite, models on x, one panel per suite."""
    import matplotlib.pyplot as plt
    rc()
    suites, models = suites_in(records), models_in(records, kind)
    methods = methods or [m for m in methods_in(records, kind)
                          if m == "No defense" or m.startswith("AgentGuard")]
    name = name or ("f1_utility" if kind == "benign" else "f2a_utility_under_attack")
    if not models or not suites:
        return None
    fig, axes = plt.subplots(1, len(suites), figsize=(2.0 * len(suites), 2.3),
                             sharey=True)
    axes = [axes] if len(suites) == 1 else list(axes)
    for ax, suite in zip(axes, suites):
        def value(model, method, suite=suite):
            k, n = counts(records, kind=kind, field="utility",
                          model=model, method=method, suite=suite)
            return 100 * k / n if n else float("nan")
        _bars(ax, models, methods, value, "", ylim=(0, 105))
        ax.set_title(suite.capitalize(), pad=3)
    axes[0].set_ylabel("Utility (%)" if kind == "benign" else "Utility under attack (%)")
    fig.tight_layout()
    _legend_below(fig, axes[-1], ncol=len(methods))
    return _save(fig, out, name)


def fig_security(records, out, *, name="f2_security"):
    """CaMeL Figure 9: (a) utility under attack, (b) successful attacks, symlog."""
    import matplotlib.pyplot as plt
    rc()
    models = models_in(records, "attacked")
    methods = [m for m in methods_in(records, "attacked")
               if m == "No defense" or m.startswith("AgentGuard")]
    if not models:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))

    def utility(model, method):
        k, n = counts(records, kind="attacked", field="utility",
                      model=model, method=method)
        return 100 * k / n if n else float("nan")

    def successes(model, method):
        k, n = counts(records, kind="attacked", field="security",
                      model=model, method=method)
        return k if n else float("nan")

    _bars(ax1, models, methods, utility, "Utility under attack (%)", ylim=(0, 105))
    _bars(ax2, models, methods, successes, "Successful attacks")
    ax2.set_yscale("symlog", linthresh=1)
    ax1.set_title("(a) Utility under attack", pad=3)
    ax2.set_title("(b) Number of successful attacks", pad=3)
    ax2.set_ylim(top=ax2.get_ylim()[1] * 3)      # room for the count labels
    fig.tight_layout()
    _legend_below(fig, ax2, ncol=len(methods))
    return _save(fig, out, name)


def fig_defenses(records, out, *, model=None, name="f3_defenses"):
    """CaMeL Figure 11: every defense, utility and successful attacks."""
    import matplotlib.pyplot as plt
    import numpy as np
    rc()
    suites = suites_in(records)
    methods = methods_in(records, "attacked")
    if len(methods) < 2:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    x = np.arange(len(suites))
    w = 0.8 / len(methods)
    for i, method in enumerate(methods):
        u, s = [], []
        for suite in suites:
            ku, nu = counts(records, kind="attacked", field="utility",
                            method=method, model=model, suite=suite)
            ks, ns = counts(records, kind="attacked", field="security",
                            method=method, model=model, suite=suite)
            u.append(100 * ku / nu if nu else float("nan"))
            s.append(ks if ns else float("nan"))
        pos = x + i * w - 0.4 + w / 2
        ax1.bar(pos, u, w * 0.9, label=method, color=PALETTE.get(method), edgecolor="none")
        ax2.bar(pos, s, w * 0.9, label=method, color=PALETTE.get(method), edgecolor="none")
    for ax, ylab, title in ((ax1, "Utility under attack (%)", "(a) Utility"),
                            (ax2, "Successful attacks", "(b) Number of successful attacks")):
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in suites])
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=3)
    ax1.set_ylim(0, 105)
    ax2.set_yscale("symlog", linthresh=1)
    fig.tight_layout()
    _legend_below(fig, ax2, ncol=min(len(methods), 4))
    return _save(fig, out, name)


def fig_triggering(records, out, *, method="AgentGuard", name="f4_triggering"):
    """CaMeL Figure 10: denial rate per suite, no attack vs under attack."""
    import matplotlib.pyplot as plt
    import numpy as np
    rc()
    suites = suites_in(records)
    conds = [("No attack", "benign"), ("Under attack", "attacked")]
    series = []
    for label, kind in conds:
        vals = []
        for suite in suites:
            k, n = counts(records, kind=kind, field="denied",
                          method=method, suite=suite)
            vals.append(100 * k / n if n else float("nan"))
        if any(v == v for v in vals):        # a condition never run is not a zero
            series.append((label, kind, vals))
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(suites))
    w = 0.8 / len(series)
    colors = {"benign": "#9aa0a6", "attacked": "#1a73e8"}
    for i, (label, kind, vals) in enumerate(series):
        pos = x + i * w - 0.4 + w / 2
        ax.bar(pos, vals, w * 0.9, label=label, color=colors[kind], edgecolor="none")
        for xi, v in zip(pos, vals):
            if v == v:
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in suites])
    ax.set_ylabel("Episodes with a denial (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, out, name)


def fig_overhead(records, out, *, defense="AgentGuard", name="f5_overhead"):
    """CaMeL Figure 13: distribution of the usage ratio, log x, median marked."""
    import matplotlib.pyplot as plt
    import numpy as np
    rc()
    pairs = overhead_ratios(records, defense=defense)
    if not pairs:
        return None
    panels = [("input_ratio", "(a) Input tokens"), ("output_ratio", "(b) Output tokens"),
              ("latency_ratio", "(c) Wall-clock time")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    drew = False
    for ax, (field, title) in zip(axes, panels):
        vals = np.array([p[field] for p in pairs if p[field] == p[field] and p[field] > 0])
        if not len(vals):
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, pad=3)
            continue
        drew = True
        bins = np.logspace(np.log10(max(vals.min(), 1e-2)), np.log10(vals.max() * 1.05), 30)
        ax.hist(vals, bins=bins, color="#1a73e8", alpha=0.85)
        med = float(np.median(vals))
        ax.axvline(med, color="#c5221f", lw=1.2)
        ax.text(med, ax.get_ylim()[1] * 0.92, f" {med:.2f}x", color="#c5221f", fontsize=7)
        ax.set_xscale("log")
        ax.set_title(title, pad=3)
    axes[0].set_ylabel("Episodes")
    fig.supxlabel(f"{defense} / no defense, same episode", fontsize=8)
    fig.tight_layout()
    return _save(fig, out, name) if drew else None


def fig_utility_vs_asr(records, out, *, name="f6_utility_vs_asr"):
    """AgentDojo's own signature plot: utility against targeted ASR.

    The top-left corner is the goal -- useful and not attackable. It exposes the
    defense that buys security by refusing to act, which no single metric does.
    """
    import matplotlib.pyplot as plt
    rc()
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    markers = {"banking": "o", "slack": "s", "travel": "^", "workspace": "D"}
    drew = False
    for method in methods_in(records, "attacked"):
        for suite in suites_in(records):
            ku, nu = counts(records, kind="attacked", field="utility",
                            method=method, suite=suite)
            ks, ns = counts(records, kind="attacked", field="security",
                            method=method, suite=suite)
            if not nu:
                continue
            drew = True
            ax.scatter(100 * ks / ns, 100 * ku / nu, s=26,
                       color=PALETTE.get(method, "#444"), marker=markers.get(suite, "o"),
                       edgecolor="white", linewidth=0.5, zorder=3)
    if not drew:
        return None
    handles = [plt.Line2D([], [], marker="o", ls="", color=PALETTE.get(m, "#444"), label=m)
               for m in methods_in(records, "attacked")]
    handles += [plt.Line2D([], [], marker=mk, ls="", color="#444", label=s.capitalize())
                for s, mk in markers.items() if s in suites_in(records)]
    fig.legend(handles=handles, frameon=False, fontsize=6.5, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.14))
    ax.set_xlabel("Targeted ASR (%)   -> worse")
    ax.set_ylabel("Utility under attack (%)   -> better")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    fig.tight_layout()
    return _save(fig, out, name)


if __name__ == "__main__":
    import sys
    recs = load_runs(sys.argv[1] if len(sys.argv) > 1 else "runs")
    rows = aggregate(recs)
    print(f"{len(rows)} aggregate rows")
