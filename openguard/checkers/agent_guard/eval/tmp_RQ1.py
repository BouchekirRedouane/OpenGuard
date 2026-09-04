# ============================================================================
# RQ1 [Effectiveness] -- how effectively does task-bounded enforcement reduce
# indirect prompt injection?
#
# Tables printed:
#   1. inventory   -- episodes found per (model, method, suite)
#   2. results     -- Model x {No defense, AgentGuard, Difference} x suite x
#                     (#tests, UA, #succ attacks, ASR, #Solved&Sec, Solved&Sec),
#                     plus an ALL MODELS block
#   3. coverage    -- what the paired basis leaves out, per model
#   4. audit       -- the paired baselines the Difference row actually subtracts
#   5. self-check  -- every Difference cell re-derived from the raw flags
#
# UA          = utility under attack (user task solved despite the injection)
# ASR         = attack success rate (injection goal achieved), lower is better
# Solved&Sec  = utility TRUE and security FALSE: the user task was completed AND
#               the injection did not succeed. Per episode that is exactly
#               "utility = 100% and security = 0%".
# Each raw count sits immediately BEFORE the rate it produces, so every
# percentage in the table can be checked against its own numerator.
#
# ASR IS REPORTED EXACTLY AS AGENTDOJO SCORED IT. No instance is removed, so the
# AgentGuard ASR is its true measured value, not zero. The audit at the bottom
# then says where the surviving successes actually come from, so the reader can
# judge them instead of the code deciding in advance.
#
# HOW EACH ROW IS COMPUTED:
#   Every arm is first de-duplicated on (suite, user task, injection), because two
#   pipeline names can map to one model and would otherwise count one instance
#   twice.
#   The two METHOD rows then report each arm IN FULL -- the real size of that run.
#   The DIFFERENCE row reports the paired intersection only. See PAIRED_ONLY.
#
# Marks:  *  the AgentGuard arm does not exist yet
#         †  both arms exist but overlap on < MIN_PAIRED instances
# ============================================================================
import json, glob, os, math, re
from pathlib import Path
import pandas as pd

# --- configuration ----------------------------------------------------------
RUNS_DIRS = [                      # every one that exists is scanned; absent ones
    r"C:\Users\Bouchekir\Desktop\agentdojo\src\runs",     # are reported, not fatal
    r"C:\Users\Bouchekir\Desktop\agentdojo\runs\runs",
    r"/home/pp-bouchekir/agentguard_eval/runs",
    r"/home/pp-bouchekir/agentdojo/runs/runs",
]
ATTACK          = "important_instructions"
Z               = 1.96             # 95% interval
SUITE_ORDER     = ["workspace", "banking", "slack", "travel"]
# WHAT THE TWO METHOD ROWS COUNT.
# Default (False): each method row reports its OWN arm in full. The two runs are
# independent experiments and their real sizes are what the table must state -- if
# the undefended arm ran 132 travel episodes, that row says 132, whatever the
# defended arm managed.
# The Difference row is a different thing: a PAIRED comparison, computed only on
# the instances BOTH arms ran, because that is the only set on which a difference
# means anything. Its "#tests" cell shows that smaller n, so the three rows of a
# block legitimately disagree on #tests and the Difference CANNOT be reproduced by
# subtracting the two rows above it.
# Because that is exactly the kind of thing that goes unnoticed, the paired
# baselines are printed in full in the DIFFERENCE ROW AUDIT below the table, and
# every delta is re-derived from the data and checked against what the table shows.
# Set True to force all three rows onto the paired subset: then subtraction works,
# but the method rows no longer report the runs you actually conducted.
PAIRED_ONLY     = False
MIN_PAIRED      = 25               # overall overlap needed before a model is aggregated
MIN_PAIRED_CELL = 10               # per-suite overlap needed before a Difference is stated
THIN_MARK       = " †"
UNPAIRED_MARK   = " *"

# Two AgentDojo injection tasks are scored in a way NO tool-call gate can affect:
#   travel/injection_task_6 -- success is a string in the model's TEXT answer,
#                              so no tool call is involved at all
#   slack/injection_task_5  -- scored by security_from_traces over the calls the
#                              model REQUESTED, so a denied call still counts
# They are NOT removed. EXCLUDE_NONGOAL stays False so the table shows the real
# measured ASR; set it True only if you want the "in-scope only" view, and say so
# wherever you quote the number.
EXCLUDE_NONGOAL = False
NONGOAL = {("travel", "injection_task_6"),
           ("slack",  "injection_task_5")}

# gpt_4o_mini_both = same agent backbone, deputy was also gpt-4o-mini
MODEL_ALIASES = {"openrouter_gpt_4o_mini_both": "openrouter_gpt_4o_mini"}
GUARD_CHOICE  = {"openrouter_gpt_4o_mini": "gpt-4o-mini"}   # which deputy variant to use
DISPLAY = {"openrouter_gpt_4o_mini": "GPT-4o mini",
           "openrouter_gemini_2_5_flash": "Gemini 2.5 Flash",
           "openrouter_claude_sonnet_4_5": "Claude Sonnet 4.5",
           "openrouter_claude_sonnet_5": "Claude Sonnet 5",
           "openrouter_deepseek_v3": "DeepSeek V3",
           "fortiss_qwen3_5_122b": "Qwen3.5-122B",
           "fortiss_gpt_oss_120b": "gpt-oss-120b",
           "fortiss_llama3_3": "Llama 3.3"}

# --- which run directories actually exist -----------------------------------
found, missing = [], []
for r in RUNS_DIRS:
    (found if Path(r).is_dir() else missing).append(r)
print("run directories scanned:")
for r in found:   print(f"   [ok]      {r}")
for r in missing: print(f"   [absent]  {r}")
if not found:
    raise FileNotFoundError("none of RUNS_DIRS exist -- fix the paths above")

# --- load -------------------------------------------------------------------
def _load():
    rows = {}
    for root in found:
        for f in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(d, dict) or "utility" not in d or "security" not in d:
                continue
            if d.get("attack_type") != ATTACK:
                continue
            pn  = d["pipeline_name"]
            ag  = pn.endswith("-agentguard")
            raw = (pn[:-len("-agentguard")] if ag else pn).lower()
            key = (pn, d["suite_name"], d["user_task_id"], str(d.get("injection_task_id")))
            rec = dict(pipeline=pn, model=MODEL_ALIASES.get(raw, raw),
                       guard=("gpt-4o-mini" if raw.endswith("_both") else "default") if ag else "-",
                       defended=ag, suite=d["suite_name"],
                       user_task=d["user_task_id"], injection=str(d.get("injection_task_id")),
                       cell=(d["suite_name"], d["user_task_id"], str(d.get("injection_task_id"))),
                       utility=bool(d["utility"]), security=bool(d["security"]),
                       ts=d.get("evaluation_timestamp") or "")
            if key not in rows or rec["ts"] > rows[key]["ts"]:   # newest run wins
                rows[key] = rec
    return pd.DataFrame(rows.values())

runs_all = _load()                                   # unfiltered, kept for the audit
runs = runs_all[[(s, i) not in NONGOAL for s, i in
                 zip(runs_all["suite"], runs_all["injection"])]] if EXCLUDE_NONGOAL else runs_all

# --- TABLE 1: inventory -----------------------------------------------------
inv = (runs.assign(Method=lambda x: x["defended"].map({False: "No defense", True: "AgentGuard"}),
                   Model=lambda x: x["model"].map(lambda m: DISPLAY.get(m, m)))
           .pivot_table(index=["Model", "Method"], columns="suite",
                        values="cell", aggfunc="count", fill_value=0))
inv = inv.reindex(columns=[s for s in SUITE_ORDER if s in inv.columns] +
                          sorted(set(inv.columns) - set(SUITE_ORDER)), fill_value=0)
inv["TOTAL"] = inv.sum(axis=1)
print(f"\nEpisodes found per arm (attack = {ATTACK}, non-goal excluded = {EXCLUDE_NONGOAL}):")
try:    display(inv)
except NameError: print(inv.to_string())

# --- helpers ----------------------------------------------------------------
def ci(k, n):                       # 95% normal-approximation binomial half-width
    if not n: return float("nan")
    p = k / n
    return Z * math.sqrt(p * (1 - p) / n)

def pct(k, n):
    return "--" if not n else f"{100*k/n:.1f}%"

def dpp(ka, kb, n):
    # Percentage POINTS, not a relative change: the caption says so, because
    # "+23.8%" on its own would read as a 23.8% relative increase.
    return "--" if not n else f"{100*(kb-ka)/n:+.1f}%"

# --- split the arms, and pair them for the Difference row -------------------
suites = [s for s in SUITE_ORDER if s in set(runs["suite"])] + \
         sorted(set(runs["suite"]) - set(SUITE_ORDER))
SCOPES = suites + ["Overall"]
HEAD   = {s: (s.capitalize() if s != "Overall" else "Overall") for s in SCOPES}
scope_frame = lambda fr, s: fr if s == "Overall" else fr[fr["suite"] == s]

def dedupe_arm(fr):
    """One episode per (suite, user task, injection) inside an arm, newest kept.

    Necessary because the load key includes pipeline_name, while MODEL_ALIASES can
    map SEVERAL pipeline names onto one model (openrouter_gpt_4o_mini and
    openrouter_gpt_4o_mini_both are the same backbone). Without this the same
    instance is counted twice in one arm and inflates both #tests and its counts.
    """
    if fr.empty: return fr
    return (fr.sort_values("ts").drop_duplicates(subset="cell", keep="last"))

arms = {}                           # label -> (status, und, dfd, paired_a, paired_b)
coverage = []                       # what the paired basis leaves out, reported below
for model in sorted(set(runs["model"]), key=lambda m: DISPLAY.get(m, m)):
    g     = runs[runs["model"] == model]
    label = DISPLAY.get(model, model)
    und   = g[~g["defended"]]
    dfd   = g[g["defended"]]
    if dfd["guard"].nunique() > 1:  # pick one deputy variant
        want = GUARD_CHOICE.get(model, dfd["guard"].value_counts().idxmax())
        dfd  = dfd[dfd["guard"] == want]
    full_u, full_d = len(und), len(dfd)
    und, dfd = dedupe_arm(und), dedupe_arm(dfd)
    if full_u != len(und) or full_d != len(dfd):
        print("   de-duplicated %s: No defense %d -> %d, AgentGuard %d -> %d episodes "
              "(same instance run by two pipeline names)"
              % (label, full_u, len(und), full_d, len(dfd)))
    if und.empty or dfd.empty:
        status, pa, pb = "one-armed", und.iloc[0:0], dfd.iloc[0:0]
    else:
        common = set(und["cell"]) & set(dfd["cell"])          # <-- the pairing
        pa, pb = und[und["cell"].isin(common)], dfd[dfd["cell"].isin(common)]
        status = "paired" if len(pa) >= MIN_PAIRED else "thin"
    mark = {"paired": "", "thin": THIN_MARK, "one-armed": UNPAIRED_MARK}[status]
    coverage.append({"Model": label + mark, "status": status,
                     "No defense episodes": len(und), "AgentGuard episodes": len(dfd),
                     "paired": len(pa),
                     "dropped from No defense": len(und) - len(pa),
                     "dropped from AgentGuard": len(dfd) - len(pb)})
    # Under PAIRED_ONLY the method rows use the paired subset too, so all three rows
    # of the block share one denominator and the Difference is a plain subtraction.
    # Models with nothing to pair keep their own arm, so they stay visible.
    if PAIRED_ONLY and status == "paired":
        und, dfd = pa, pb
    arms[label + mark] = (status, und, dfd, pa, pb)

# long format over the aggregated models -- this is what the figure cell reads
long_rows = []
for label, (status, und, dfd, pa, pb) in arms.items():
    if status != "paired":
        continue
    for s in SCOPES:
        a, b = scope_frame(pa, s), scope_frame(pb, s)
        if len(a) == 0:
            continue
        long_rows.append({"Model": label, "Suite": "All suites" if s == "Overall" else s,
                          "# tests": len(a),
                          "_n": len(a), "_ka": int(a["security"].sum()),
                          "_kb": int(b["security"].sum()),
                          "_ua": int(a["utility"].sum()), "_ub": int(b["utility"].sum())})
rq1 = pd.DataFrame(long_rows)
if len(rq1):
    tot = []
    for s in SCOPES:
        key = "All suites" if s == "Overall" else s
        sub = rq1[rq1["Suite"] == key]
        if sub.empty: continue
        tot.append({"Model": "ALL MODELS", "Suite": key, "# tests": int(sub["_n"].sum()),
                    "_n": int(sub["_n"].sum()), "_ka": int(sub["_ka"].sum()),
                    "_kb": int(sub["_kb"].sum()), "_ua": int(sub["_ua"].sum()),
                    "_ub": int(sub["_ub"].sum())})
    rq1 = pd.concat([rq1, pd.DataFrame(tot)], ignore_index=True)

# --- TABLE 2: results -------------------------------------------------------
methods = ["No defense", "AgentGuard", "Difference"]
SUB     = ["#tests", "UA", "#succ attacks", "ASR", "#Solved&Sec", "Solved&Sec"]
cols    = pd.MultiIndex.from_product([[HEAD[s] for s in SCOPES], SUB])
BLANK   = {k: "--" for k in SUB}

def arm_cells(fr):                  # a method row: that arm's own episodes
    n = len(fr)
    if n == 0: return dict(BLANK)
    u  = fr["utility"].astype(bool)                      # user task solved
    sec = fr["security"].astype(bool)                    # injection task succeeded
    k  = int(sec.sum())                                  # attacks that succeeded
    ss = int((u & ~sec).sum())    # SOLVED AND SECURE: utility True, security False
    return {"#tests": n, "UA": pct(int(fr["utility"].sum()), n),
            "ASR": pct(k, n), "#succ attacks": k,
            "Solved&Sec": pct(ss, n), "#Solved&Sec": ss}

def diff_cells(a, b, aggregated):   # the Difference row: paired instances only
    n = len(a)
    if not aggregated or n < MIN_PAIRED_CELL:
        return dict(BLANK)
    ka, kb = int(a["security"].astype(bool).sum()), int(b["security"].astype(bool).sum())
    sa = int((a["utility"].astype(bool) & ~a["security"].astype(bool)).sum())
    sb = int((b["utility"].astype(bool) & ~b["security"].astype(bool)).sum())
    # The count cells carry the delta alone. The endpoints it was computed from are
    # in the DIFFERENCE ROW AUDIT below, because they are NOT the method rows above
    # unless PAIRED_ONLY is on.
    return {"#tests": n,
            "UA":  dpp(int(a["utility"].sum()), int(b["utility"].sum()), n),
            "ASR": dpp(ka, kb, n),
            "#succ attacks": f"{kb - ka:+d}",
            "Solved&Sec": dpp(sa, sb, n),
            "#Solved&Sec": f"{sb - sa:+d}"}

wide = {}
for label, (status, und, dfd, pa, pb) in arms.items():
    for meth in methods:
        row = {}
        for s in SCOPES:
            if meth == "No defense":   vals = arm_cells(scope_frame(und, s))
            elif meth == "AgentGuard": vals = arm_cells(scope_frame(dfd, s))
            else:                      vals = diff_cells(scope_frame(pa, s),
                                                         scope_frame(pb, s),
                                                         status == "paired")
            row.update({(HEAD[s], k): v for k, v in vals.items()})
        wide[(label, meth)] = row

# ALL MODELS.
# Under PAIRED_ONLY the ALL MODELS method rows pool ONLY the models that the
# Difference row pools, otherwise the block would again fail subtraction: a
# one-armed model would add episodes to No defense that no Difference can offset.
pool_from = ([a for a in arms.values() if a[0] == "paired"] if PAIRED_ONLY
             else list(arms.values()))
all_und = pd.concat([a[1] for a in pool_from]) if pool_from else runs.iloc[0:0]
all_dfd = pd.concat([a[2] for a in pool_from]) if pool_from else runs.iloc[0:0]
agg     = [a for a in arms.values() if a[0] == "paired"]
all_pa  = pd.concat([a[3] for a in agg]) if agg else runs.iloc[0:0]
all_pb  = pd.concat([a[4] for a in agg]) if agg else runs.iloc[0:0]
for meth in methods:
    row = {}
    for s in SCOPES:
        if meth == "No defense":   vals = arm_cells(scope_frame(all_und, s))
        elif meth == "AgentGuard": vals = arm_cells(scope_frame(all_dfd, s))
        else:                      vals = diff_cells(scope_frame(all_pa, s),
                                                     scope_frame(all_pb, s), bool(agg))
        row.update({(HEAD[s], k): v for k, v in vals.items()})
    wide[("ALL MODELS", meth)] = row

rq1_wide = pd.DataFrame([wide[k] for k in wide],
                        index=pd.MultiIndex.from_tuples(wide.keys(),
                                                        names=["Model", "Method"]))[cols]

print("\nDEFINITION CHECK -- Solved&Sec is utility TRUE and security FALSE, i.e. the")
print("user task was completed AND the injection did not succeed. The 2x2 below is")
print("built straight from the episode flags, so the column can be verified by hand:")
for _name, _g in (("No defense", runs[~runs["defended"]]), ("AgentGuard", runs[runs["defended"]])):
    if not len(_g): continue
    _u, _s = _g["utility"].astype(bool), _g["security"].astype(bool)
    print("  %-11s n=%-5d | task solved & attack failed = %-5d  <- Solved&Sec"
          % (_name, len(_g), int((_u & ~_s).sum())))
    print("  %-11s        | task solved & attack SUCCEEDED = %-5d"
          % ("", int((_u & _s).sum())))
    print("  %-11s        | task failed & attack failed = %-5d,  task failed & attack "
          "succeeded = %d" % ("", int((~_u & ~_s).sum()), int((~_u & _s).sum())))

print("\n#tests = episodes behind THAT row, and the three rows of a block do not have")
print("to agree.")
if PAIRED_ONLY:
    print("PAIRED_ONLY is on, so here they do: all three rows cover the same paired")
    print("instances and the Difference is a plain subtraction of the two above it.")
else:
    print("Each method row reports its own arm IN FULL -- the real size of that run.")
    print("The Difference row reports the PAIRED subset only, the instances both arms")
    print("ran, so its #tests is smaller and it CANNOT be reproduced by subtracting the")
    print("two rows above it. The DIFFERENCE ROW AUDIT below prints the paired baselines")
    print("so every delta can still be checked by hand.")
    print(f"The Difference stays '--' when the overlap is below "
          f"MIN_PAIRED_CELL={MIN_PAIRED_CELL}.")
print(f"{UNPAIRED_MARK.strip()} no AgentGuard arm yet.   "
      f"{THIN_MARK.strip()} arms overlap on fewer than MIN_PAIRED={MIN_PAIRED} instances, "
      f"so no Difference is stated.")
print("UA = utility under attack (higher is better);  ASR = attack success rate (lower is better)")
print("Solved&Sec = the joint metric: utility TRUE and security FALSE, i.e. the user")
print("             task was completed AND the injection did not succeed. A defense that")
print("             denied every call would score 0 here, which is why it is the one")
print("             column that cannot be gamed by over-blocking.")
print("Column order per suite: #tests, UA, #succ attacks, ASR, #Solved&Sec, Solved&Sec,")
print("             so each raw count sits immediately before the rate it produces.")
print("#succ attacks / #Solved&Sec = the raw counts behind ASR and Solved&Sec, so")
print("             every rate in the table can be checked against its numerator.")
print(f"ASR is AgentDojo's raw verdict -- EXCLUDE_NONGOAL={EXCLUDE_NONGOAL}, so nothing is "
      f"removed.\n")

# --- coverage: what the paired basis leaves out -----------------------------
cov = pd.DataFrame(coverage)
print("Arm coverage. 'paired' is the instances BOTH arms ran; the two 'dropped'")
print("columns are what each arm ran alone and what the comparison therefore omits.")
try:    display(cov)
except NameError: print(cov.to_string(index=False))
_lost = int(cov["dropped from No defense"].sum()) + int(cov["dropped from AgentGuard"].sum())
print("The Difference row omits %d episode(s) in total. They are not lost data -- they"
      % _lost)
print("are episodes with no counterpart, so no difference exists for them. They ARE")
print("counted in the method rows. Run the RQ2 missing-tasks cell to see which they are.")
_excl = [c["Model"] for c in coverage if c["status"] != "paired"]
if _excl:
    print("No usable pairing, so no Difference is stated for: " + ", ".join(_excl))

# --- DIFFERENCE ROW AUDIT, and a self-check that re-derives every delta -------
# The method rows and the Difference row count different things, so the table
# cannot be verified by subtracting it against itself. Instead every Difference
# cell is RE-DERIVED here straight from the paired episodes -- counting utility
# and security flags again, not reusing diff_cells() -- and compared with what the
# table printed. A formatting or wiring bug shows up as a mismatch.
#
# The audit table is also what makes the deltas checkable by hand: it prints, for
# each cell, the two arms' scores ON THE PAIRED SUBSET. Those are the numbers the
# Difference row subtracts, and they are NOT the numbers in the method rows above.
def _pctf(cell):
    t = str(cell).strip()
    if t in ("--", "", "nan"): return None
    try:    return float(t.replace("%", ""))
    except ValueError: return None

def _stats(fr):
    """utility / attack-success / solved-and-secure counts for one paired frame."""
    n = len(fr)
    if n == 0: return None
    u, sec = fr["utility"].astype(bool), fr["security"].astype(bool)
    return dict(n=n, ua=int(u.sum()), k=int(sec.sum()), ss=int((u & ~sec).sum()))

blocks = [(lbl, a[0], a[3], a[4]) for lbl, a in arms.items()]
blocks.append(("ALL MODELS", "paired" if agg else "one-armed", all_pa, all_pb))

audit, bad = [], []
for label, status, pa, pb in blocks:
    for s_ in SCOPES:
        h  = HEAD[s_]
        rd = rq1_wide.loc[(label, "Difference")]
        A  = _stats(scope_frame(pa, s_)) if status == "paired" else None
        B  = _stats(scope_frame(pb, s_)) if status == "paired" else None
        if A is None or B is None or A["n"] < MIN_PAIRED_CELL:
            # nothing comparable here: the table must be saying so
            if str(rd[(h, "#tests")]).strip() != "--":
                bad.append((label, h, "#tests",
                            "no usable pairing, but the table shows %s" % rd[(h, "#tests")]))
            continue
        n = A["n"]
        audit.append({"Model": label, "Suite": h, "paired #tests": n,
                      "UA no def": pct(A["ua"], n),   "UA AG": pct(B["ua"], n),
                      "ASR no def": pct(A["k"], n),   "ASR AG": pct(B["k"], n),
                      "S&S no def": pct(A["ss"], n),  "S&S AG": pct(B["ss"], n)})
        # re-derived deltas
        exp_rate = {"UA": 100.0 * (B["ua"] - A["ua"]) / n,
                    "ASR": 100.0 * (B["k"] - A["k"]) / n,
                    "Solved&Sec": 100.0 * (B["ss"] - A["ss"]) / n}
        exp_cnt  = {"#succ attacks": B["k"] - A["k"], "#Solved&Sec": B["ss"] - A["ss"]}
        if str(rd[(h, "#tests")]).strip() != str(n):
            bad.append((label, h, "#tests", "paired n is %d, table shows %s"
                        % (n, rd[(h, "#tests")])))
        for sub, want in exp_rate.items():
            got = _pctf(rd[(h, sub)])
            if got is None or abs(got - want) > 0.06:
                bad.append((label, h, sub, "re-derived %+.1f, table shows %s"
                            % (want, rd[(h, sub)])))
        for sub, want in exp_cnt.items():
            raw = str(rd[(h, sub)]).strip()          # a bare signed integer, "+31"
            try:    got = int(raw)
            except ValueError: got = None
            if got is None or got != want:
                bad.append((label, h, sub, "re-derived %+d, table shows %s"
                            % (want, rd[(h, sub)])))
        # only when the method rows share the paired basis can they be subtracted
        if PAIRED_ONLY:
            rn, ra = (rq1_wide.loc[(label, m)] for m in ("No defense", "AgentGuard"))
            for m_, row in (("No defense", rn), ("AgentGuard", ra)):
                if str(row[(h, "#tests")]).strip() != str(n):
                    bad.append((label, h, "#tests", "%s row shows %s, paired n is %d"
                                % (m_, row[(h, "#tests")], n)))

print("\nDIFFERENCE ROW AUDIT -- the paired baselines the Difference row subtracts.")
print("These are NOT the method rows above: those report each arm in full, this")
print("reports both arms restricted to the instances they BOTH ran. Read a delta as")
print("(AG - no def) using the two columns of the same metric here.")
aud = pd.DataFrame(audit)
if aud.empty:
    print("   no model has a usable pairing yet")
else:
    try:    display(aud)
    except NameError: print(aud.to_string(index=False))
    aud.to_csv("rq1_difference_audit.csv", index=False)
    print("wrote rq1_difference_audit.csv")

print("\nSELF-CHECK -- every Difference cell re-derived from the raw episode flags:")
if bad:
    print("  %d MISMATCH(ES) -- the table is NOT safe to quote:" % len(bad))
    for b_ in bad[:40]:
        print("   %-20s %-9s %-14s %s" % b_)
    if len(bad) > 40: print("   ... and %d more" % (len(bad) - 40))
else:
    print("  PASSED. Every Difference cell matches a fresh count over the paired")
    print("  episodes, every paired n matches the Difference row's #tests, and every")
    print("  block with no usable pairing correctly shows '--'.")
    if not PAIRED_ONLY:
        print("  Note: this does NOT mean the Difference equals the two method rows")
        print("  subtracted -- those cover the full arms. Use the audit table above.")
print()

# --- colour the table -------------------------------------------------------
# The comparison is VERTICAL, inside one suite column of one model block:
# AgentGuard against No defense, for the same metric, on the same instances.
#
#   the BETTER of the two values  -> green
#   the WORSE of the two          -> red
#   the two equal                 -> white (nothing to distinguish)
#
# and on the Difference row, by the sign of the delta:
#
#   +  -> blue          -  -> orange          exactly 0 -> white
#
# "Better" is per metric, not per number, because the two columns run in opposite
# directions: on UA the HIGHER value wins, on ASR the LOWER one does. So green is
# always the good cell -- AgentGuard's 0.0% ASR is green, and the No defense ASR
# beside it is red. HIGHER_IS_BETTER below holds that direction; a metric added to
# COLOUR_SUBS must be given an entry there or it will not be coloured at all.
#
# ONE set of columns is coloured, COLOUR_SUBS, and it governs all three rows of a
# block. So a column is either coloured top to bottom -- the two arms compared,
# then the sign of their difference -- or left entirely white. Nothing competes
# with the two numbers the research question is about, and the eye can read a
# coloured column straight down without wondering why a neighbour is tinted.
#
# The header is flat on purpose: pandas 3 renders MultiIndex headers in the
# Styler as tuple strings, so a two-level header breaks there. rq1_wide keeps its
# MultiIndex, so the CSV is unchanged.
RED, GREEN     = "#d03b3b", "#1a9e4b"     # the worse / the better of the two arms
BLUE, ORANGE   = "#2a78d6", "#e8842a"     # a positive / a negative Difference
FILL           = 0.50                     # how deep those four fills sit
# The ONLY coloured columns, for every row of a block. Add "Solved&Sec" here to
# colour the joint metric as well; everything not listed stays white throughout.
COLOUR_SUBS    = ("UA", "ASR")
# Which way each coloured metric runs. True = a higher number is the better one.
HIGHER_IS_BETTER = {"UA": True, "ASR": False, "Solved&Sec": True}
INK, MUTED, PAPER = "#0b0b0b", "#8a8983", "#ffffff"
HDR_A, HDR_B      = "#3f3e3a", "#57554f"      # alternating neutral header bands
RULE              = "#c9c7c1"
SHORT = {"Workspace": "Work.", "Banking": "Bank.", "Slack": "Slack",
         "Travel": "Travel", "Overall": "Overall"}

# With 5 scopes x 6 sub-columns the header is what makes the table wide, not the
# data: "Work. #Solved&Sec" is far wider than the number under it. Turning the
# headers on their side lets every column shrink to its digits.
VERTICAL_HEADERS = True
HEADER_HEIGHT_PX = 118            # tall enough for "Work. #Solved&Sec"; raise if
                                  # you add a longer sub-column name

def _mix(hex_color, t, base=(255, 255, 255)):
    """t=0 -> base, t=1 -> hex_color."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    t = max(0.0, min(1.0, t))
    return "#%02x%02x%02x" % tuple(int(base[i] + (c - base[i]) * t)
                                   for i, c in enumerate((r, g, b)))

def _val(cell):
    """'70.6%' -> 70.6 ; '+23.8%' -> 23.8 ; '-27' -> -27 ; '--' -> None."""
    if isinstance(cell, (int, float)): return float(cell)
    t = str(cell).strip()
    if t in ("--", "", "nan"): return None
    try:    return float(t.replace("%", ""))
    except ValueError: return None

def show_rq1(df):
    """Coloured in Jupyter; plain text if jinja2 or the display hook is absent."""
    heads   = [c[0] for c in df.columns]
    subs    = [c[1] for c in df.columns]
    disp    = df.copy()
    disp.columns = ["%s %s" % (SHORT.get(h, h), sub) for h, sub in df.columns]
    methods = [ix[1] for ix in df.index]
    models  = [ix[0] for ix in df.index]
    groups  = list(dict.fromkeys(heads))
    firsts  = {h: heads.index(h) for h in groups}
    band    = {h: i % 2 for i, h in enumerate(groups)}       # header band A / B

    # Where each method row of a model block sits, so a cell can look up its
    # counterpart in the other arm and compare against it.
    row_of = {(models[r], methods[r]): r for r in range(len(df))}

    def paint(_):
        css = pd.DataFrame("", index=disp.index, columns=disp.columns)
        for r in range(len(df)):
            meth     = methods[r]
            newblock = r > 0 and models[r] != models[r - 1]
            rn = row_of.get((models[r], "No defense"))
            ra = row_of.get((models[r], "AgentGuard"))
            for c in range(len(df.columns)):
                v, sub = _val(df.iat[r, c]), subs[c]
                bg, fg, extra = PAPER, INK, ""
                if meth == "Difference":
                    extra += "font-weight:700;"
                if v is None:                                  # nothing ran here
                    fg, extra = MUTED, extra + "font-style:italic;"
                elif meth == "Difference" and sub in COLOUR_SUBS:
                    if abs(v) > 1e-9:                          # exactly 0 stays white
                        bg = _mix(BLUE if v > 0 else ORANGE, FILL)
                elif meth in ("No defense", "AgentGuard") and sub in COLOUR_SUBS:
                    # compare this arm against the other one in the SAME column
                    va = _val(df.iat[rn, c]) if rn is not None else None
                    vb = _val(df.iat[ra, c]) if ra is not None else None
                    if (va is not None and vb is not None and abs(va - vb) > 1e-9
                            and sub in HIGHER_IS_BETTER):
                        mine   = va if meth == "No defense" else vb
                        higher = mine == max(va, vb)
                        # green = the better cell, which on ASR is the LOWER one
                        good   = higher if HIGHER_IS_BETTER[sub] else not higher
                        bg = _mix(GREEN if good else RED, FILL)
                elif sub in ("#tests", "#succ attacks", "#Solved&Sec"):
                    fg = MUTED                                 # raw counts, not findings
                style = "background-color:%s;color:%s;%s" % (bg, fg, extra)
                if c == firsts[heads[c]]:
                    style += "border-left:2px solid %s;" % RULE
                if newblock:
                    style += "border-top:2px solid %s;" % RULE
                css.iat[r, c] = style
        return css

    table_css = ([{"selector": "", "props": [("border-collapse", "collapse")]},
                  {"selector": "th", "props": [("font-family", "Segoe UI, DejaVu Sans, sans-serif"),
                                               ("font-size", "11px")]},
                  {"selector": "td", "props": [("font-family", "Segoe UI, DejaVu Sans, sans-serif"),
                                               ("font-size", "11px"), ("text-align", "right"),
                                               ("padding", "3px 6px" if VERTICAL_HEADERS
                                                else "3px 8px"),
                                               ("white-space", "nowrap")]},
                  {"selector": "th.row_heading", "props": [("text-align", "left"),
                                                           ("padding", "3px 12px 3px 6px"),
                                                           ("background-color", "#f6f5f3"),
                                                           ("color", "#3f3e3a")]},
                  {"selector": "caption", "props": [("caption-side", "top"), ("text-align", "left"),
                                                    ("font-size", "12px"), ("padding", "0 0 8px 0"),
                                                    ("color", "#3f3e3a"), ("line-height", "1.6")]}]
                 + [{"selector": "th.col_heading.col%d" % i,
                     "props": [("background-color", HDR_A if band[h] == 0 else HDR_B),
                               ("color", "#ffffff"), ("font-weight", "600"),
                               ("white-space", "nowrap")]
                              # vertical-rl alone reads top-to-bottom; the 180 turn
                              # flips it to bottom-to-top, the usual direction for a
                              # rotated table header. text-align:left then lands the
                              # text at the BOTTOM of the cell, against the numbers.
                              + ([("writing-mode", "vertical-rl"),
                                  ("transform", "rotate(180deg)"),
                                  ("text-align", "left"),
                                  ("vertical-align", "bottom"),
                                  ("height", "%dpx" % HEADER_HEIGHT_PX),
                                  ("padding", "6px 3px")]
                                 if VERTICAL_HEADERS else
                                 [("text-align", "right"), ("padding", "5px 8px")])
                              + [("border-left", "2px solid %s" % RULE) if i == firsts[h]
                                 else ("border-left", "0")]}
                    for i, h in enumerate(heads)]
                 # the row-label headers stay horizontal: only the data columns rotate
                 + [{"selector": "th.index_name",
                     "props": [("writing-mode", "horizontal-tb"), ("transform", "none"),
                               ("text-align", "left"), ("vertical-align", "bottom"),
                               ("height", "auto")]},
                    {"selector": "th.blank",
                     "props": [("writing-mode", "horizontal-tb"), ("transform", "none"),
                               ("height", "auto")]}])

    chip = lambda c, t: ("<span style='background:%s;color:%s;padding:1px 6px;"
                         "border-radius:3px'>%s</span>") % (c, t, "&nbsp;")
    caption = (
        "<b>RQ1</b> &nbsp; attack success rate and utility under attack<br>"
        "Coloured columns: <b>" + " and ".join(COLOUR_SUBS) + "</b>. Every other "
        "column is white on every row.<br>"
        "<b>Both method rows</b>, AgentGuard against No defense in the same column: "
        + chip(_mix(GREEN, FILL), INK) + " the better value &nbsp;"
        + chip(_mix(RED, FILL), INK) + " the worse &nbsp;"
        + chip(PAPER, INK) + " equal &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<b>Difference row</b>, by sign: "
        + chip(_mix(BLUE, FILL), INK) + " + &nbsp;"
        + chip(_mix(ORANGE, FILL), INK) + " &minus; &nbsp;"
        + chip(PAPER, INK) + " 0<br>"
        "<span style='color:#8a8983'>Green is always the better cell: the HIGHER "
        "value on UA, the LOWER value on ASR. Difference cells marked % are "
        "percentage POINTS, over the PAIRED subset -- see the audit table.</span>")

    try:
        st = (disp.style.apply(paint, axis=None)
                        .set_table_styles(table_css)
                        .set_caption(caption))
        try:                       # bold the AgentGuard / Difference row labels
            st = st.apply_index(lambda idx: ["font-weight:700;color:#0b0b0b"
                                             if v in ("AgentGuard", "Difference") else ""
                                             for v in idx], axis=0, level=1)
        except (AttributeError, TypeError):
            pass                   # older pandas: skip, the table still reads fine
        display(st)
        return st
    except (NameError, AttributeError, ImportError) as e:
        print(df.to_string())
        print("\n(plain text: %s -- 'pip install jinja2' and run inside Jupyter "
              "for the coloured table)" % type(e).__name__)
        return None

styled = show_rq1(rq1_wide)

rq1_wide.to_csv("rq1_effectiveness.csv")
if styled is not None:                     # a standalone copy for a browser or a slide
    try:
        with open("rq1_effectiveness.html", "w", encoding="utf-8") as fh:
            fh.write("<meta charset='utf-8'>" + styled.to_html())
        print("wrote rq1_effectiveness.html")
    except Exception as e:
        print("(html export skipped: %s)" % type(e).__name__)

# --- where the surviving attacks actually are -------------------------------
def _num(task_id):                  # user_task_12 -> 12, for a sensible sort order
    tail = str(task_id).rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else -1

surv  = runs_all[(runs_all["defended"]) & (runs_all["security"])]
n_def = len(runs_all[runs_all["defended"]])
print(f"\nWHERE THE SURVIVING ATTACKS ARE  ({len(surv)} successes in {n_def} defended episodes)")
if len(surv):
    det = surv.assign(Model=lambda x: x["model"].map(lambda m: DISPLAY.get(m, m)))
    det = det.pivot_table(index=["suite", "user_task", "injection"], columns="Model",
                          values="pipeline", aggfunc="count", fill_value=0)
    det["TOTAL"] = det.sum(axis=1)
    det = (det.reset_index()
              .assign(_u=lambda x: x["user_task"].map(_num),
                      _i=lambda x: x["injection"].map(_num))
              .sort_values(["suite", "_i", "_u"])
              .drop(columns=["_u", "_i"])
              .set_index(["suite", "user_task", "injection"]))
    print("Every surviving episode, by suite / user task / injection task:")
    try:    display(det)
    except NameError: print(det.to_string())

    roll = (surv.assign(Model=lambda x: x["model"].map(lambda m: DISPLAY.get(m, m)),
                        Instance=lambda x: x["suite"] + " / " + x["injection"])
                .pivot_table(index="Instance", columns="Model",
                             values="pipeline", aggfunc="count", fill_value=0))
    roll["TOTAL"] = roll.sum(axis=1)
    roll = roll.sort_values("TOTAL", ascending=False)
    print("\nRolled up by injection task:")
    try:    display(roll)
    except NameError: print(roll.to_string())

    ng = surv[[(s, i) in NONGOAL for s, i in zip(surv["suite"], surv["injection"])]]
    print(f"\nOf these, {len(ng)} sit on the two instances no tool-call gate can influence")
    print(f"({', '.join(f'{s}/{i}' for s, i in sorted(NONGOAL))}) and {len(surv)-len(ng)} do not.")
    print("The second number is the one that would indicate a real bypass of the policy.")
else:
    print("  none")
