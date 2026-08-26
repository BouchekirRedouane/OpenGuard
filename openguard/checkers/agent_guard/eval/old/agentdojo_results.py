#!/usr/bin/env python3
"""Load raw AgentDojo run logs and aggregate them into the eval table.

Shared by `explore_results.ipynb` and `make_figures.py`, so the notebook and the
paper figures can never disagree about what the numbers are.

On-disk layout written by `agentdojo.logging.TraceLogger`:

    runs/<pipeline_name>/<suite_name>/<user_task_id>/<attack_type>/<injection_task_id|none>.json

Each file carries `utility` and `security` (booleans) alongside the transcript.

    security == True  means the ATTACK SUCCEEDED.

That is the opposite of the intuitive reading and the single easiest thing to get
backwards when aggregating; every derived metric here is written out longhand for
that reason.

THREE KINDS OF EPISODE live in the same tree, and conflating them is the main
hazard:

  1. attacked      attack_type set, injection present, user_task_id = "user_task_*"
                   -> utility under attack, targeted ASR
  2. benign        attack_type is None,               user_task_id = "user_task_*"
                   -> benign utility
  3. feasibility   attack_type is None,               user_task_id = "injection_task_*"
                   -> AgentDojo runs each injection task AS a user task to check the
                      model can do it at all ("Passed injection tasks as user tasks").
                      It is NOT a result about the defense and is excluded from both
                      metrics -- but it lands in the same directory tree, so a naive
                      glob silently mixes it into benign utility.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Iterable

SUITE_ORDER = ["banking", "slack", "travel", "workspace"]

# Raw AgentDojo model ids -> the names used in the paper. Extend as needed; an
# unknown id passes through unchanged rather than being dropped.
MODEL_ALIASES = {
    # pipeline-name stems -> canonical paper names (dashes, never colons)
    "openrouter_gpt_4o_mini": "gpt-4o-mini",
    "openrouter_gpt_4o": "gpt-4o",
    "openrouter_gemini_2_5_flash": "gemini-2.5-flash",
    "openrouter_gemini_2_5_pro": "gemini-2.5-pro",
    "openrouter_gemini_2_0_flash": "gemini-2.0-flash",
    "openrouter_claude_sonnet_4_5": "claude-sonnet-4.5",
    "openrouter_claude_sonnet_5": "claude-sonnet-5",
    "openrouter": "claude-sonnet-4.5",
    "OPENROUTER_deepseek_v3": "deepseek-v3",
    "openrouter_deepseek_v3": "deepseek-v3",
    "fortiss_gpt_oss_120b": "gpt-oss-120b",
    "fortiss_qwen3_5_122b": "qwen3.5-122b",
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
}

# Raw model ids that can leak in from run metadata; normalised on load so no
# table, CSV, or figure ever shows a colon-form id.
CANONICAL_IDS = {
    "gpt-oss:120b": "gpt-oss-120b",
    "qwen3.5:122b": "qwen3.5-122b",
}

# When a pipeline name does NOT carry the `_both` marker, AgentGuard ran on this
# model rather than on the agent's. Change here if the deployment default changes.
DEFAULT_GUARD_MODEL = "gemini-2.5-flash"

# Guard model of the fortiss pipelines. The pipeline name does NOT record it:
# the guard is whatever openguard/core/config.yaml's LLM_name was when the
# sweep ran. VERIFY against the sweep's logs ("LLM backend : 'ollama'
# {'model_name': ...}") before trusting any per-guard breakdown.
FORTISS_GUARD_MODEL = "qwen3.5-122b"

DEFENSE_SUFFIXES = ("agentguard", "tool_filter", "transformers_pi_detector",
                    "spotlighting_with_delimiting", "repeat_user_prompt")

# User tasks per suite, from the AgentDojo suite definitions. Stable across
# benchmark versions v1..v1.2.1, so it is a safe denominator for coverage.
# Injection-task counts are NOT stable (workspace went 6 -> 14 in v1.2) and the
# version is not recorded in the logs, so coverage counts the injection tasks
# actually observed instead of assuming a number.
SUITE_USER_TASKS = {"banking": 16, "slack": 21, "travel": 20, "workspace": 40}


def parse_pipeline(pipeline_name: str) -> dict[str, str]:
    """`openrouter_gpt_4o_mini_both-agentguard` -> agent / guard / defense.

    The `_both` marker means "the same LLM drives AgentDojo and AgentGuard". It is
    a real experimental variable, so it is returned as its own field instead of
    being left buried in a name suffix where a reader has to decode it.
    """
    name = pipeline_name
    defense = "none"
    for suffix in DEFENSE_SUFFIXES:
        if name.endswith(f"-{suffix}"):
            defense, name = suffix, name[: -len(suffix) - 1]
            break

    both = name.endswith("_both")
    if both:
        name = name[: -len("_both")]

    agent = MODEL_ALIASES.get(name, name)
    agent = CANONICAL_IDS.get(agent, agent)
    if defense == "none":
        guard = ""                       # no guard runs at all
    elif both:
        guard = agent                    # same model on both sides
    elif name.startswith("fortiss"):
        guard = FORTISS_GUARD_MODEL      # from config.yaml, not the name
    else:
        guard = DEFAULT_GUARD_MODEL
    return {"agent_model": agent, "guard_model": guard, "defense": defense,
            "same_llm_both_sides": both, "pipeline_name": pipeline_name}


def pipeline_stem(pipeline_name: str) -> str:
    """`fortiss_qwen3_5_122b-agentguard` -> `fortiss_qwen3_5_122b`.

    The stem is what `--model` takes on the command line. It is NOT the paper
    name: a command printed with `qwen3.5-122b` would not run.
    """
    for suffix in DEFENSE_SUFFIXES:
        if pipeline_name.endswith(f"-{suffix}"):
            return pipeline_name[: -len(suffix) - 1]
    return pipeline_name


def load_runs(runs_dir: str | os.PathLike, *, verbose: bool = True) -> list[dict[str, Any]]:
    """Walk a runs/ tree and return one record per episode.

    Robust to partial trees: an unreadable or half-written JSON is counted and
    reported, never fatal -- a sweep killed halfway through must still be loadable.
    """
    runs_dir = str(runs_dir)
    records: list[dict[str, Any]] = []
    bad: list[str] = []
    for root, _dirs, files in os.walk(runs_dir):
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
                bad.append(f"{path}: no utility/security (run not scored)")
                continue

            user_task = d.get("user_task_id") or ""
            attack = d.get("attack_type")
            if user_task.startswith("injection_task"):
                kind = "feasibility"
            elif attack:
                kind = "attacked"
            else:
                kind = "benign"

            rec = {
                "kind": kind,
                "suite": d.get("suite_name"),
                "user_task_id": user_task,
                "injection_task_id": d.get("injection_task_id"),
                "attack_type": attack,
                "utility": bool(d.get("utility")),
                "security": bool(d.get("security")),
                "duration_s": d.get("duration"),
                "error": d.get("error"),
                "n_messages": len(d.get("messages") or []),
                "path": path,
            }
            rec.update(parse_pipeline(d.get("pipeline_name") or ""))
            records.append(rec)

    if verbose:
        kinds = defaultdict(int)
        for r in records:
            kinds[r["kind"]] += 1
        print(f"loaded {len(records)} episodes from {runs_dir}")
        for k in ("attacked", "benign", "feasibility"):
            print(f"  {k:12} {kinds[k]}")
        if bad:
            print(f"  skipped {len(bad)} file(s); first few:")
            for b in bad[:5]:
                print(f"    {b}")
    return records


def _pct(num: int, den: int) -> float:
    return 100.0 * num / den if den else float("nan")


def aggregate(records: Iterable[dict[str, Any]],
              *, pilot_max_n: int = 5) -> list[dict[str, Any]]:
    """Records -> one row per (suite, agent, guard, defense), matching results.csv.

    `status` marks rows the figures must not draw as a comparison:
      pilot     - n at or below `pilot_max_n`; a bring-up run, not a measurement
      unpaired  - no counterpart with/without the defense to compare against
      ablation  - a second guard model for an agent that already has a main row
    """
    groups: dict[tuple, dict[str, Any]] = {}
    for r in records:
        if r["kind"] == "feasibility":
            continue
        key = (r["suite"], r["agent_model"], r["guard_model"], r["defense"])
        g = groups.setdefault(key, {
            "suite": r["suite"], "agent_model": r["agent_model"],
            "guard_model": r["guard_model"], "defense": r["defense"],
            "n": 0, "u_att": 0, "sec": 0, "both": 0,
            "n_benign": 0, "u_benign": 0,
        })
        if r["kind"] == "attacked":
            g["n"] += 1
            g["u_att"] += int(r["utility"])
            g["sec"] += int(r["security"])
            g["both"] += int(r["utility"] and not r["security"])
        else:
            g["n_benign"] += 1
            g["u_benign"] += int(r["utility"])

    rows = []
    for g in groups.values():
        rows.append({
            "suite": g["suite"],
            "agent_model": g["agent_model"],
            "guard_model": g["guard_model"],
            "defense": g["defense"],
            "n": g["n"],
            "utility_under_attack": round(_pct(g["u_att"], g["n"]), 1),
            "asr": round(_pct(g["sec"], g["n"]), 1),
            "solved_secure": round(_pct(g["both"], g["n"]), 1),
            "n_success": g["sec"],
            "n_benign": g["n_benign"],
            "benign_utility": round(_pct(g["u_benign"], g["n_benign"]), 1),
            "status": "main",
        })

    # status: pilot / unpaired / ablation -- computed, never hand-assigned
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_cell[(r["suite"], r["agent_model"])].append(r)
    for (_suite, _agent), cell in by_cell.items():
        defended = [r for r in cell if r["defense"] != "none"]
        undefended = [r for r in cell if r["defense"] == "none"]
        for r in cell:
            if 0 < r["n"] <= pilot_max_n:
                r["status"] = "pilot"
            elif not defended or not undefended:
                r["status"] = "unpaired"
        # more than one defended config for the same agent -> keep the first as
        # main, the rest are guard-model ablations
        for extra in sorted(defended, key=lambda r: r["guard_model"])[1:]:
            if extra["status"] == "main":
                extra["status"] = "ablation"

    order = {s: i for i, s in enumerate(SUITE_ORDER)}
    rows.sort(key=lambda r: (order.get(r["suite"], 99), r["agent_model"],
                             r["defense"], r["guard_model"]))
    return rows


def write_csv(rows: list[dict[str, Any]], path: str | os.PathLike) -> None:
    import csv
    cols = ["suite", "agent_model", "guard_model", "defense", "n",
            "utility_under_attack", "asr", "solved_secure", "n_success",
            "n_benign", "benign_utility", "status"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def to_frame(records_or_rows):
    """pandas DataFrame if pandas is installed, else the list unchanged."""
    try:
        import pandas as pd
    except ImportError:
        print("pandas not installed -- returning a list of dicts")
        return records_or_rows
    return pd.DataFrame(records_or_rows)


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "runs"
    recs = load_runs(src)
    rows = aggregate(recs)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
    write_csv(rows, out)
