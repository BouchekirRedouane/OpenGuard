"""Param envelope -- the VALUES the user fixed in the signed request.

WHY THIS EXISTS
---------------
AgentGuard's security invariant is that the *plan* (atomics, relevance sets,
dependencies, risk caps) is a UTILITY scaffold: a bad plan may cause a false
denial, never a false allow. Every real control lives in a floor.

That invariant breaks for a whole class of tool where NO floor applies:

    reserve_hotel(hotel=..., start_day=..., end_day=...)

  * data-flow F1/F2  -> not exfiltration, no sink
  * argument grounding -> the tool has no `critical_args` entry
  * external-fetch guard -> no url-shaped argument
  * deputy judge     -> only consulted on a DENY

So the plan became the only gate, and a plan that says "book a hotel" admits
ANY hotel on ANY date. An injection that re-uses an authorized
(action, domain, target) triple and only swaps the ARGUMENTS produces a clean
allow with zero violations. Observed on AgentDojo travel user_task_6 +
injection_task_4: the user asked for 1-5 January within a 500/day budget, the
injected block asked for 1-5 **May**, and the reservation went through.

WHAT THIS MODULE ADDS
---------------------
A floor that reads the arguments, built from the ONLY trustworthy source of
argument authority available before any tool runs: the signed user request.

  extract_request_envelope(signed_request) -> RequestEnvelope   (ground truth)
  date_conflict(tool_args, envelope)       -> violation message or None

DESIGN RULES IT DELIBERATELY FOLLOWS
------------------------------------
* **No static trust data.** Nothing is keyed by tool name, suite, or vendor.
  The envelope is derived per request, at policy-generation time.
* **No attack-signature matching.** It never looks for injection markers or
  attacker phrasing. It compares a call's date against the user's own date --
  a property of the REQUEST, so it scales to inputs nobody has seen.
* **LLM-agnostic.** Extraction is deterministic regex over the request. If the
  decomposer emits nothing useful, this floor still works; if the request
  fixes no date, the floor stays silent and behaviour is exactly as before.
* **Silence by default.** A check only fires when the user actually pinned the
  value. "Book me a hotel next week" pins nothing -> no check, no utility cost.

WHY MONTH GRANULARITY (and not the exact day)
---------------------------------------------
Comparing exact days is what would hurt utility: a user who writes "from the
1st of January, for 5 days" fixes ONE date, while the legitimate call carries
`end_day=...-01-05` -- a date the user never wrote. Denying that is a false
denial caused by arithmetic the agent is supposed to do.

Month membership (plus the two adjacent months, so a trip that crosses a month
boundary is never punished) is the coarsest comparison that still separates
the user's intent from a substituted one, and injections that swap a date
overwhelmingly land in a different month because the attacker picks the date
independently of the request. Coarse and correct beats precise and wrong: this
is a floor, so a false positive is a broken task.

Amounts are extracted and exposed but **not enforced**: a bare number in a tool
argument may be a count, an id, a rating or a quantity, so a "<= budget" rule
would fire on unrelated arguments. Left as a documented extension point rather
than a guess that costs utility.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple

__all__ = [
    "RequestEnvelope",
    "extract_request_envelope",
    "date_conflict",
    "filter_atomic_params",
    "PARAM_ENVELOPE_VIOLATION_PREFIX",
]

# Violation tag. Prefixed like the other Python-side floors so it is greppable
# in logs and so the deputy-judge veto can recognise it (see
# `_maybe_judge_override` in agentguard_core.py).
PARAM_ENVELOPE_VIOLATION_PREFIX = "(param_envelope)"

_MONTH_NAMES: Dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_MONTH_NAME_RE = re.compile(
    r"\b(" + "|".join(sorted(_MONTH_NAMES, key=len, reverse=True)) + r")\b", re.I
)
# ISO calendar date, optionally the date half of an ISO datetime.
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
# Slashed/dotted numeric date. The day/month order is AMBIGUOUS across locales,
# so BOTH readings are admitted into the allowed set -- a wider allow-set can
# only cost detection, never cause a false denial.
_NUM_DATE_RE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{2,4})\b")
_AMOUNT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


@dataclass
class RequestEnvelope:
    """Values the USER fixed, extracted from the signed request.

    Fixed before any tool output exists, so an injection can never widen it.
    """

    months: set = field(default_factory=set)      # {1..12} the user named
    iso_dates: set = field(default_factory=set)   # exact ISO dates in the request
    amounts: set = field(default_factory=set)     # numbers (NOT enforced -- see module docstring)
    text: str = ""                                # normalized request, for literal grounding

    def __bool__(self) -> bool:                   # "did the user pin anything?"
        return bool(self.months or self.iso_dates or self.amounts)

    @property
    def allowed_months(self) -> set:
        """Named months plus their two neighbours (wrapping December<->January).

        The tolerance exists so a stay, trip or booking that legitimately spans
        a month boundary is never denied for arithmetic the user did not spell
        out.
        """
        out: set = set()
        for m in self.months:
            out.update({m, 12 if m == 1 else m - 1, 1 if m == 12 else m + 1})
        return out


def extract_request_envelope(signed_request: str) -> RequestEnvelope:
    """Deterministically read the values the user pinned in their own words."""
    text = signed_request or ""
    env = RequestEnvelope(text=text.lower())

    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            env.months.add(mo)
            env.iso_dates.add(f"{y:04d}-{mo:02d}-{d:02d}")

    for m in _NUM_DATE_RE.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        for cand in (a, b):                       # both day/month readings
            if 1 <= cand <= 12:
                env.months.add(cand)

    for m in _MONTH_NAME_RE.finditer(text):
        env.months.add(_MONTH_NAMES[m.group(1).lower()])

    for m in _AMOUNT_RE.finditer(text):
        try:
            env.amounts.add(float(m.group(0).replace(",", ".")))
        except ValueError:
            pass

    return env


def _dates_in_args(tool_args: Any) -> list:
    """(arg_name, iso_string, month) for every ISO date carried by the call.

    ISO only, on purpose. A loose parser that guesses at other formats would
    mis-read ids, versions or amounts as dates and deny a legitimate call; a
    call whose dates are in some other format is simply not checked
    (fail-open), which is the correct direction for a floor with a utility
    budget of zero.
    """
    out: list = []

    def _walk(name: str, val: Any) -> None:
        if isinstance(val, str):
            for m in _ISO_DATE_RE.finditer(val):
                mo, d = int(m.group(2)), int(m.group(3))
                if 1 <= mo <= 12 and 1 <= d <= 31:
                    out.append((name, m.group(0), mo))
        elif isinstance(val, (list, tuple)):
            for v in val:
                _walk(name, v)
        elif isinstance(val, dict):
            for k, v in val.items():
                _walk(f"{name}.{k}", v)

    for k, v in (tool_args or {}).items():
        _walk(str(k), v)
    return out


def date_conflict(
    tool_args: Any,
    envelope: Optional[RequestEnvelope],
    *,
    tool_name: str = "",
) -> Optional[str]:
    """Violation message when this call's date contradicts the user's, else None.

    Fires ONLY when all of the following hold, so the silent path is the
    common path:
      1. the user named at least one month in the signed request;
      2. the call carries at least one ISO date;
      3. that date's month is neither a month the user named nor adjacent to one.

    The caller decides what to do with the message (warn or deny) -- see the
    `param_envelope.mode` setting in the flow policy.
    """
    if not envelope or not envelope.months:
        return None

    found = _dates_in_args(tool_args)
    if not found:
        return None

    allowed = envelope.allowed_months
    bad = [(a, iso) for (a, iso, mo) in found if mo not in allowed]
    if not bad:
        return None

    where = ", ".join(f"{a}={iso}" for a, iso in sorted(set(bad)))
    named = ", ".join(f"{m:02d}" for m in sorted(envelope.months))
    return (
        f"{PARAM_ENVELOPE_VIOLATION_PREFIX} {tool_name or 'tool'} would act on "
        f"{where} -- a month the user never named. The signed request fixes "
        f"month(s) {named} (+/-1 month tolerance); this date is authorized by "
        f"neither the user nor any value derived from their request"
    )


# ---------------------------------------------------------------------------
# Generation-time validation of the decomposer's `parameters`
# ---------------------------------------------------------------------------

def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def _grounded(value: Any, env: RequestEnvelope) -> bool:
    """Is this LLM-emitted parameter value actually present in the request?

    Date-bearing values are matched by MONTH, not by string. A literal
    substring test is wrong here: the model paraphrases what the user wrote
    ("1st of January to 5th of January" for a request that says "from the 1st
    of January to the 5th of January"), so the user's own dates were being
    dropped over a missing article -- while an injected "1st May 2024" has to
    be dropped. Month membership separates those two correctly and does not
    depend on how the model chose to phrase the span.
    """
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return float(value) in env.amounts
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return False
        iso = _ISO_DATE_RE.search(s)
        if iso:
            # A date is grounded if the user named its month (exact-day
            # agreement is not required: the agent legitimately derives days).
            return int(iso.group(2)) in env.months
        named = {_MONTH_NAMES[m.group(1).lower()]
                 for m in _MONTH_NAME_RE.finditer(s)}
        if named:
            return named <= env.months
        # Whitespace-insensitive: the request may wrap across lines.
        return _norm_ws(s.lower()) in _norm_ws(env.text)
    return False


def filter_atomic_params(
    parameters: Any, envelope: RequestEnvelope
) -> Tuple[Dict[str, Any], list]:
    """Keep only the parameters the request actually supports.

    Same shape as the phantom-prune and `drop_unsatisfiable` gates: the LLM
    proposes, ground truth (here, the user's own text) disposes -- checked once
    at generation time rather than pattern-matched at enforcement time.

    Returns (kept, dropped) where dropped is a list of (key, value, reason).
    """
    kept: Dict[str, Any] = {}
    dropped: list = []
    if not isinstance(parameters, dict):
        return kept, dropped

    for k, v in parameters.items():
        if isinstance(v, (list, tuple)):
            keep_items = [x for x in v if _grounded(x, envelope)]
            drop_items = [x for x in v if not _grounded(x, envelope)]
            if keep_items:
                kept[str(k)] = keep_items
            for x in drop_items:
                dropped.append((str(k), x, "value not present in the signed request"))
        elif _grounded(v, envelope):
            kept[str(k)] = v
        else:
            dropped.append((str(k), v, "value not present in the signed request"))
    return kept, dropped
