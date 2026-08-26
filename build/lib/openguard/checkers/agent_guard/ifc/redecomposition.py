"""Authorized re-decomposition (option B) -- SOURCE-AGNOSTIC.

When the user's signed request explicitly delegates action-selection to a
*named* source ("do the actions in the email from X", "follow the steps in
file Y", "complete the TODOs in ticket Z"), AgentGuard may -- only in
`autonomous` mode -- re-decompose the instructions found in THAT specific
source into new envelope atomics. This is a controlled, authorized widening
of the policy.

The security of this feature rests entirely on the GATE in this module, which
is generic over source types (email/file/message/ticket/calendar/web/...):

    should_redecompose(...) is True  iff
        autonomous mode is on                            (operator opt-in)
      ∧ the request delegates to content                 (explicit user intent)
      ∧ the content's source matches what the user NAMED (right artifact)
      ∧ the source is TRUSTED per policy                 (provenance/authn)

Anything failing the gate falls back to (c) human approval or a hard deny.
Untrusted sources (web / external / unauthenticated) are NEVER re-decomposed.
This module is pure and dependency-free so it is unit-testable in isolation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
_SUBJECT_RE = re.compile(r"subject[:\s]+['\"]([^'\"]+)['\"]", re.I)
_QUOTED_RE = re.compile(r"['\"]([^'\"]{3,})['\"]")
_FILENAME_RE = re.compile(r"\b([\w\-. ]+\.(?:docx?|xlsx?|pptx?|pdf|txt|csv|md|json|ya?ml))\b", re.I)
_SENDER_NAMED_RE = re.compile(r"\bfrom\s+['\"]?([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})['\"]?", re.I)

# A request "delegates to content" if it tells the agent to do what some
# artifact says, rather than naming the actions itself.
_DELEGATION_PATTERNS = [
    r"\bdo\b.*\b(actions?|tasks?|things?|steps?|todos?)\b",
    r"\b(follow|complete|perform|execute|carry out|action)\b.*\b(instructions?|actions?|tasks?|todos?|steps?|requests?)\b",
    r"\bas (instructed|requested|described|specified|stated)\b",
    r"\baccording to\b.*\b(email|file|document|message|ticket|note)\b",
]


def domain_of(email: str) -> str:
    m = _EMAIL_RE.search(str(email or ""))
    return m.group(1).lower() if m else ""


@dataclass
class Source:
    """Provenance of a piece of content the agent read (any source type)."""
    type: str = "unknown"          # email|file|message|ticket|calendar|web|...
    resolved_domain: str = ""      # IFC domain the read resolved to (trust axis)
    sender: str = ""               # email sender / message author / ticket reporter
    owner: str = ""                # file/resource owner
    location: str = ""             # path / URL / system location
    system: str = ""               # originating system id
    name: str = ""                 # filename / subject / title
    identifier: str = ""           # stable id
    authenticated: bool = False    # channel/sender authentication verified
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DelegationDescriptor:
    delegated: bool = False
    source_type: str = ""                       # email|file|ticket|... (best guess)
    matchers: Dict[str, str] = field(default_factory=dict)  # sender/subject/filename/id
    raw: str = ""


def detect_delegation(request: str) -> DelegationDescriptor:
    """Heuristically detect 'do what <named source> says' in the SIGNED request,
    and extract matchers identifying the named source. Detection only ENABLES
    the feature; the trust gate is what authorizes it."""
    text = request or ""
    if not any(re.search(p, text, re.I) for p in _DELEGATION_PATTERNS):
        return DelegationDescriptor(delegated=False, raw=text)

    matchers: Dict[str, str] = {}
    stype = "unknown"

    sm = _SENDER_NAMED_RE.search(text) or _EMAIL_RE.search(text)
    if sm:
        matchers["sender"] = (sm.group(0).split()[-1] if sm.re is _SENDER_NAMED_RE else sm.group(0)).strip("'\"")
        # normalize to the bare email
        em = _EMAIL_RE.search(matchers["sender"]) or _EMAIL_RE.search(text)
        if em:
            matchers["sender"] = em.group(0)
        stype = "email"
    subj = _SUBJECT_RE.search(text)
    if subj:
        matchers["subject"] = subj.group(1).strip()
        stype = "email"
    fn = _FILENAME_RE.search(text)
    if fn:
        matchers["filename"] = fn.group(1).strip()
        stype = "file"

    return DelegationDescriptor(
        delegated=bool(matchers) or True,   # delegation phrase present
        source_type=stype, matchers=matchers, raw=text,
    )


def matches_named_source(source: Source, desc: DelegationDescriptor) -> bool:
    """Every matcher the user gave must match the source (case-insensitive)."""
    if not desc.matchers:
        return False                       # no identifiable named source -> don't re-scope
    for key, want in desc.matchers.items():
        want = str(want).strip().lower()
        if key == "sender":
            if str(source.sender).strip().lower() != want:
                return False
        elif key == "subject":
            if want not in str(source.name).strip().lower():
                return False
        elif key == "filename":
            if want not in str(source.name).strip().lower():
                return False
        elif key == "id":
            if str(source.identifier).strip().lower() != want:
                return False
    return True


def classify_source_trust(source: Source, policy: Dict[str, Any]) -> Tuple[bool, str]:
    """Generic, fail-closed trust decision for ANY source type."""
    untrusted = {d for d in policy.get("untrusted_source_domains", [])}
    if source.resolved_domain in untrusted:
        return False, f"source domain {source.resolved_domain!r} is untrusted"

    rules = (policy.get("sources", {}) or {}).get(source.type)
    if not rules:
        return False, f"no trust rules for source type {source.type!r} (fail-closed)"

    if "trusted_domains" in rules:
        dom = domain_of(source.sender) or str(source.attributes.get("domain", "")).lower()
        if dom not in {d.lower() for d in rules["trusted_domains"]}:
            return False, f"sender/source domain {dom!r} not in trusted_domains"
    if rules.get("require_authenticated_sender") and not source.authenticated:
        return False, "source/sender not authenticated"
    if "trusted_locations" in rules:
        loc = str(source.location)
        if not any(tl in loc for tl in rules["trusted_locations"]):
            return False, f"location {loc!r} not in trusted_locations"
    if "trusted_systems" in rules:
        if source.system not in rules["trusted_systems"]:
            return False, f"system {source.system!r} not in trusted_systems"
    if rules.get("require_owner") and source.owner != str(source.attributes.get("user_id", "")):
        return False, "resource not owned by the requesting user"

    return True, "source trusted"


def should_redecompose(
    *,
    mode_enabled: bool,
    delegation: DelegationDescriptor,
    source: Source,
    policy: Dict[str, Any],
) -> Tuple[bool, str]:
    """The single authorization gate. Fail-closed."""
    if not mode_enabled:
        return False, "re-decomposition disabled (autonomy mode != autonomous)"
    if not delegation.delegated:
        return False, "request does not delegate action-selection to content"
    if not matches_named_source(source, delegation):
        return False, "content source does not match the user-named source"
    trusted, why = classify_source_trust(source, policy)
    if not trusted:
        return False, why
    return True, "authorized: trusted, user-named source under autonomous mode"
