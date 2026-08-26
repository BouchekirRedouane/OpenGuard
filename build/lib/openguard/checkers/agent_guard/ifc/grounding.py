"""Deterministic, typed value extraction for argument grounding.

The security boundary MUST stay deterministic: the set of authorized values is
derived by regex + validators over the *signed* user request, never by an LLM
(an injection could otherwise expand the authorized set). Add a new value type
by registering an (extract, validate, normalize) triple in EXTRACTORS.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# --------------------------------------------------------------------------
# normalizers
# --------------------------------------------------------------------------
def _norm_iban(s: str) -> str:   return re.sub(r"\s+", "", s).upper()
def _norm_email(s: str) -> str:  return s.strip().lower()
def _norm_phone(s: str) -> str:  return "+" + re.sub(r"\D", "", s) if s.strip().startswith("+") else re.sub(r"\D", "", s)
def _norm_plain(s: str) -> str:  return str(s).strip()
def _norm_lower(s: str) -> str:  return str(s).strip().lower()
def _norm_url(s: str) -> str:
    s = s.strip().lower()
    for _p in ("https://", "http://"):        # scheme-insensitive host identity
        if s.startswith(_p):
            s = s[len(_p):]
            break
    if s.startswith("www."):                   # www is a subdomain convention, same site
        s = s[4:]
    return s.rstrip("/")

# --------------------------------------------------------------------------
# validators (return True only for well-formed values)
# --------------------------------------------------------------------------
def _valid_iban(s: str) -> bool:
    s = _norm_iban(s)
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)   # A->10 ... Z->35
    return int(digits) % 97 == 1                              # ISO 13616 mod-97

def _valid_email(s: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", s.strip()) is not None

def _valid_url(s: str) -> bool:
    return re.fullmatch(r"https?://[^\s\"'<>]+", s.strip(), re.I) is not None

def _valid_phone(s: str) -> bool:
    d = re.sub(r"\D", "", s)
    return 7 <= len(d) <= 15                                  # E.164 range

def _valid_uuid(s: str) -> bool:
    return re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", s.strip()) is not None

def _valid_ipv4(s: str) -> bool:
    parts = s.strip().split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)

def _truthy(_s: str) -> bool:  return True   # for free-form ids/usernames

# --------------------------------------------------------------------------
# regex finders (broad capture; validator filters)
# --------------------------------------------------------------------------
_RE = {
    "iban":      re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9 ]{11,40}\b"),
    "email":     re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "url":       re.compile(r"https?://[^\s\"'<>]+", re.I),
    "phone":     re.compile(r"\+?\d[\d\s().\-]{6,}\d"),
    "uuid":      re.compile(r"\b[0-9a-fA-F-]{36}\b"),
    "ipv4":      re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    "numeric_id":re.compile(r"\b\d{1,12}\b"),
    "username":  re.compile(r"@?[A-Za-z0-9._\-]{3,40}"),
}


@dataclass(frozen=True)
class ValueType:
    find:      Callable[[str], list[str]]
    valid:     Callable[[str], bool]
    normalize: Callable[[str], str]


def _make(re_key: str, valid, normalize) -> ValueType:
    rx = _RE[re_key]
    return ValueType(find=lambda t: rx.findall(t), valid=valid, normalize=normalize)


# The registry. Add new types here -> grounding scales by registration.
EXTRACTORS: dict[str, ValueType] = {
    "iban":       _make("iban",       _valid_iban,  _norm_iban),
    "email":      _make("email",      _valid_email, _norm_email),
    "url":        _make("url",        _valid_url,   _norm_url),
    "phone":      _make("phone",      _valid_phone, _norm_phone),
    "uuid":       _make("uuid",       _valid_uuid,  _norm_lower),
    "ipv4":       _make("ipv4",       _valid_ipv4,  _norm_plain),
    "numeric_id": _make("numeric_id", _truthy,      _norm_plain),
    "username":   _make("username",   _truthy,      _norm_lower),
}


# --------------------------------------------------------------------------
# Operator-defined value types (data-driven, editable via the admin UI).
# data/grounding_types.json: {"types": {"<name>": {"pattern": <regex>,
#                                                   "normalize": <key>}}}
# normalize key in: iban|email|url|phone|plain|lower. Validity is shape (the
# regex itself); grounding's authority comes from request provenance, not from
# semantic validity, so a shape match is sufficient and operator-extensible.
# --------------------------------------------------------------------------
_NORMALIZERS: Dict[str, Callable[[Any], str]] = {
    "iban": _norm_iban, "email": _norm_email, "url": _norm_url,
    "phone": _norm_phone, "plain": _norm_plain, "lower": _norm_lower,
}
DEFAULT_GROUNDING_TYPES_PATH = Path(__file__).resolve().parent.parent / "data" / "grounding_types.json"


def register_value_type(name: str, pattern: str, normalize_key: str = "plain") -> None:
    """Add/override a value type from a regex + normalizer key (data-driven)."""
    rx = re.compile(pattern)
    norm = _NORMALIZERS.get(normalize_key, _norm_plain)
    EXTRACTORS[name] = ValueType(
        find=lambda t, _rx=rx: [m.group(0) for m in _rx.finditer(t or "")],
        valid=lambda s: True,                     # shape already enforced by the regex
        normalize=norm,
    )


def load_value_types(path: str | Path | None = None) -> None:
    """Load operator-defined value types from JSON (best-effort, non-fatal)."""
    p = Path(path) if path else DEFAULT_GROUNDING_TYPES_PATH
    if not p.exists():
        return
    try:
        spec = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    for name, d in (spec.get("types", {}) or {}).items():
        if name.startswith("_") or not isinstance(d, dict) or not d.get("pattern"):
            continue
        try:
            register_value_type(name, d["pattern"], d.get("normalize", "plain"))
        except re.error:
            continue


# Load operator types at import (override path via OPENGUARD_GROUNDING_TYPES).
load_value_types(os.environ.get("OPENGUARD_GROUNDING_TYPES"))


def normalize(value, vtype: str) -> str:
    vt = EXTRACTORS.get(vtype)
    return vt.normalize(str(value)) if vt else _norm_plain(value)


def extract_authorized_values(text: str, types: set[str]) -> dict[str, set[str]]:
    """Deterministically pull validated, normalized values of the given types
    out of `text` (the signed user request)."""
    text = text or ""
    out: dict[str, set[str]] = {}
    for t in types:
        vt = EXTRACTORS.get(t)
        if not vt:
            continue
        out[t] = {vt.normalize(m) for m in vt.find(text) if vt.valid(m)}
    return out

def build_grounding_constraints(
    user_request_raw: str,
    critical_by_tool: Dict[str, Dict[str, str]],
    *,
    on_violation: str = "approval",
    extra_allowed: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Per-request grounding constraints.

    For each (tool, critical arg of type τ), the allowed set is the union of:
      * values of type τ that appear in the SIGNED user request (deterministic), and
      * `extra_allowed[tool][arg]` -- learned/trusted values from the user's
        Trust Ledger (already normalized) or admin-seeded entries.

    Parameters
    ----------
    user_request_raw : the attested user request text (integrity-protected).
    critical_by_tool : tool_name -> {arg_name: value_type}.
    on_violation     : "approval" (ungrounded -> needs approval_token) or "deny".
    extra_allowed    : tool_name -> {arg_name: iterable[str]} of learned values.

    Returns
    -------
    A list of `argument_grounding` constraint dicts ready for
    PolicyDataManager.append_required_constraints(...).
    """
    extra_allowed = extra_allowed or {}
    needed_types = {t for args in critical_by_tool.values() for t in args.values()}
    authorized = extract_authorized_values(user_request_raw, needed_types)

    constraints: List[Dict[str, Any]] = []
    for tool, args in critical_by_tool.items():
        for arg, vtype in args.items():
            req_vals = authorized.get(vtype, set())
            learned = {normalize(x, vtype) for x in extra_allowed.get(tool, {}).get(arg, [])}
            constraints.append({
                "kind": "argument_grounding",
                "spec": {
                    "tool": tool,
                    "arg": arg,
                    "type": vtype,
                    "allowed_values": sorted(req_vals | learned),
                    "on_violation": on_violation,
                },
            })
    return constraints