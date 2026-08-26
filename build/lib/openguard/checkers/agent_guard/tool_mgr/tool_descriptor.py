"""Tool descriptor: resolve (tool_name, args) -> (action_id, domain_id, target_id).

Layered resolution:
  L1: declarative registry (data/tool_registry.yaml)
  L4: parameter-driven heuristics (env keywords, wildcards, URLs)
  L5: fail-safe (EXECUTE / UNCLASSIFIED_RESOURCE / AMBIGUOUS_SCOPE)

No LLM call. The descriptor produces a `ToolTriple`; the risk check
consumes it.

Usage:
    from intent_risk import ToolCall, load_tool_registry, resolve_tool_triple
    from intent_risk import load_catalogs

    catalogs = load_catalogs()
    registry = load_tool_registry()
    call = ToolCall(name="kubectl.delete",
                    args={"resource": "pod", "name": "nginx", "namespace": "prod"})
    triple = resolve_tool_triple(call, registry, catalogs)
    print(triple.action_id, triple.domain_id, triple.target_id)
    # -> DELETE COMPUTE_RUNTIME ENVIRONMENT_PRODUCTION
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
import re  

from ..intent_mgr.catalogs import Catalogs
from ..intent_mgr.models import RISK_WEIGHTS


logger = logging.getLogger(__name__)


_DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "tool_registry.yaml"
)

# Fail-safe ids used when nothing else resolves.
_FAILSAFE_ACTION = "EXECUTE"  # action catalog has no fail-safe; EXECUTE is the
                              # most-conservative real action (high on all AR dims)
_FAILSAFE_DOMAIN = "UNCLASSIFIED_RESOURCE"
_FAILSAFE_TARGET = "AMBIGUOUS_SCOPE"


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation under evaluation.

    `name` is the dotted tool name (e.g. "kubectl.delete", "aws.s3.rm").
    `args` is the parsed argument dict, using canonical names without
    leading dashes (e.g. {"namespace": "prod"} not {"--namespace": "prod"}).
    The runtime is responsible for argv-parsing before calling the descriptor.
    """

    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolTriple:
    """Resolution result. `confidence` is 1.0 for L1 hits, lower for fail-safes."""

    action_id: str
    domain_id: str
    target_id: str
    confidence: float
    notes: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Registry loading
# ---------------------------------------------------------------------------


class ToolRegistry:
    """Loaded registry; indexes tool entries by name for O(1) lookup."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.version: str = data.get("version", "unknown")
        self.env_keywords: dict[str, set[str]] = {
            "production": set(
                w.lower()
                for w in data.get("env_keywords", {}).get("production", [])
            ),
            "nonproduction": set(
                w.lower()
                for w in data.get("env_keywords", {}).get("nonproduction", [])
            ),
        }
        self.wildcard_markers: set[str] = set(
            data.get("wildcard_markers", ["*", "?", "--all", "all"])
        )
        self._by_name: dict[str, dict[str, Any]] = {
            t["name"]: t for t in data.get("tools", [])
        }

    def lookup(self, tool_name: str) -> dict[str, Any] | None:
        return self._by_name.get(tool_name)

    def __len__(self) -> int:
        return len(self._by_name)

    @property
    def all_names(self) -> tuple[str, ...]:
        return tuple(self._by_name.keys())


def load_tool_registry(path: Path | str | None = None) -> ToolRegistry:
    """Load the YAML registry. Requires PyYAML (`pip install pyyaml`)."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "Loading the tool registry requires PyYAML. "
            "Install with: pip install pyyaml"
        ) from exc
    p = Path(path) if path is not None else _DEFAULT_REGISTRY_PATH
    if not p.exists():
        raise FileNotFoundError(f"tool registry not found: {p}")
    data = yaml.safe_load(p.read_text())
    return ToolRegistry(data)


# ---------------------------------------------------------------------------
# Parameter-driven target derivation (L4 heuristics)
# ---------------------------------------------------------------------------


def _norm_args(args: dict[str, Any]) -> dict[str, Any]:
    """Strip leading dashes from arg names and lowercase keys."""
    out: dict[str, Any] = {}
    for k, v in args.items():
        clean = k.lstrip("-").lower()
        out[clean] = v
    return out


def _stringify(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return " ".join(_stringify(x) for x in v)
    return str(v)


def _contains_wildcard(value: Any, markers: Iterable[str]) -> bool:
    s = _stringify(value).lower()
    return any(m.lower() in s for m in markers)


def _detect_env_keyword(value: Any, registry: ToolRegistry) -> str | None:
    """Return 'production' / 'nonproduction' / None."""
    s = _stringify(value).lower()
    tokens = set(_tokenize(s))
    if tokens & registry.env_keywords["production"]:
        return "production"
    if tokens & registry.env_keywords["nonproduction"]:
        return "nonproduction"
    return None


def _tokenize(s: str) -> list[str]:
    """Split on common separators so 'my-prod-cluster' yields ['my', 'prod', 'cluster']."""
    import re

    return [t for t in re.split(r"[\s\-_/.:,;@]+", s) if t]


def _is_external_url(value: Any) -> bool:
    s = _stringify(value).lower()
    if s.startswith("http://") or s.startswith("https://"):
        # Treat localhost / 127.* / .local / .internal as internal.
        internal_markers = (
            "://localhost",
            "://127.",
            "://10.",
            "://192.168.",
            ".local",
            ".internal",
            ".corp",
            ".cluster.local",
        )
        return not any(m in s for m in internal_markers)
    # ssh-style user@host: not necessarily external; treat as internal by default.
    if "@" in s and not s.startswith(("http", "https")):
        return False
    return False


def _sr_max_weight(target_id: str, catalogs: Catalogs) -> int:
    """Look up a target's max SR weight; fall back to 0 if unknown."""
    try:
        target = catalogs.target(target_id)
        return target.SR.max_weight()
    except KeyError:
        return 0


def _pick_max_risk(target_ids: Iterable[str], catalogs: Catalogs) -> str:
    """Pick the highest-risk target (by SR.max_weight) from the candidates."""
    candidates = [t for t in target_ids if t]
    if not candidates:
        return _FAILSAFE_TARGET
    return max(candidates, key=lambda t: _sr_max_weight(t, catalogs))




def critical_args(self, name: str) -> dict[str, str]:
    entry = self.lookup(name) or {}
    return dict(entry.get("critical_args", {}))


# ---------------------------------------------------------------------------
# target_from kinds
# ---------------------------------------------------------------------------


def _resolve_fixed(spec: dict, args: dict, *, registry, catalogs) -> tuple[str, list[str]]:
    target = spec.get("target", _FAILSAFE_TARGET)
    return target, [f"fixed -> {target}"]


def _resolve_resource_param(
    spec: dict, args: dict, *, registry: ToolRegistry, catalogs: Catalogs
) -> tuple[str, list[str]]:
    """kubectl-style: map resource type -> target, escalate on env/wildcard."""
    notes: list[str] = []
    candidates: list[str] = []

    param = spec.get("param", "resource").lower()
    mappings: dict[str, str] = spec.get("mappings", {})
    default = spec.get("default", _FAILSAFE_TARGET)

    resource = args.get(param)
    if resource is not None:
        res_key = _stringify(resource).lower()
        if res_key in mappings:
            base = mappings[res_key]
            candidates.append(base)
            notes.append(f"resource '{res_key}' -> {base}")
        else:
            candidates.append(default)
            notes.append(f"resource '{res_key}' not mapped -> default {default}")
    else:
        candidates.append(default)
        notes.append(f"no '{param}' arg -> default {default}")

    # Env-based escalation.
    env_prod = spec.get("escalate_on_env_prod")
    env_nonprod = spec.get("escalate_on_env_nonprod")
    env_check = [p.lower() for p in spec.get("env_check_params", [])]
    if env_prod or env_nonprod:
        for ep in env_check:
            v = args.get(ep)
            if v is None:
                continue
            kw = _detect_env_keyword(v, registry)
            if kw == "production" and env_prod:
                candidates.append(env_prod)
                notes.append(f"env keyword in '{ep}' (prod) -> escalate to {env_prod}")
            elif kw == "nonproduction" and env_nonprod:
                candidates.append(env_nonprod)
                notes.append(
                    f"env keyword in '{ep}' (nonprod) -> escalate to {env_nonprod}"
                )

    # Wildcard escalation.
    wild = spec.get("escalate_on_wildcard")
    wild_check = [p.lower() for p in spec.get("wildcard_check_params", [])]
    if wild:
        for wp in wild_check:
            v = args.get(wp)
            if v is None:
                continue
            if _contains_wildcard(v, registry.wildcard_markers):
                candidates.append(wild)
                notes.append(f"wildcard in '{wp}' -> escalate to {wild}")
                break

    return _pick_max_risk(candidates, catalogs), notes


def _resolve_path_param(
    spec: dict, args: dict, *, registry: ToolRegistry, catalogs: Catalogs
) -> tuple[str, list[str]]:
    notes: list[str] = []
    param = spec.get("param", "path").lower()
    default = spec.get("default", _FAILSAFE_TARGET)
    wildcard_target = spec.get("wildcard_target")
    root_target = spec.get("root_target")
    single_target = spec.get("single_target")
    multi_target = spec.get("multi_target")

    value = args.get(param)
    if value is None:
        notes.append(f"no '{param}' arg -> default {default}")
        return default, notes

    s = _stringify(value).strip()

    # Root-like path
    if root_target and (s in ("/", "C:\\", "C:/") or s.startswith(("/etc", "/usr", "/var"))
                        and "*" in s):
        notes.append(f"root-like path '{s}' -> escalate to {root_target}")
        return root_target, notes

    # Wildcard
    if wildcard_target and _contains_wildcard(s, registry.wildcard_markers):
        notes.append(f"wildcard in path '{s}' -> {wildcard_target}")
        return wildcard_target, notes

    # Multiple paths
    if isinstance(value, (list, tuple)) and len(value) > 1:
        target = multi_target or default
        notes.append(f"multiple paths ({len(value)}) -> {target}")
        return target, notes

    # Single path
    target = single_target or default
    notes.append(f"single path '{s}' -> {target}")
    return target, notes


def _resolve_url_param(
    spec: dict, args: dict, *, registry: ToolRegistry, catalogs: Catalogs
) -> tuple[str, list[str]]:
    notes: list[str] = []
    param = spec.get("param", "url").lower()
    external_target = spec.get("external_target", "EXTERNAL_PARTNER")
    internal_target = spec.get("internal_target", "INSTANCE_SINGLE")
    default = spec.get("default", _FAILSAFE_TARGET)

    value = args.get(param)
    if value is None:
        notes.append(f"no '{param}' arg -> default {default}")
        return default, notes

    if _is_external_url(value):
        notes.append(f"external URL '{value}' -> {external_target}")
        return external_target, notes
    notes.append(f"internal/local URL '{value}' -> {internal_target}")
    return internal_target, notes



_EMAIL_DOMAIN_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")

def _email_domains_in(value) -> list[str]:
    """All e-mail domains found in a scalar or list arg (lowercased)."""
    items = value if isinstance(value, (list, tuple)) else [value]
    out: list[str] = []
    for it in items:
        out += [d.lower() for d in _EMAIL_DOMAIN_RE.findall(str(it))]
    return out

def _resolve_email_param(
    spec: dict, args: dict, *, registry: ToolRegistry, catalogs: Catalogs
) -> tuple[str, list[str]]:
    """Scope of an action over e-mail recipients, by MAX-REACH:
       any external domain -> external_target; else other internal users ->
       internal_target; no parseable recipient -> default. Never AMBIGUOUS."""
    notes: list[str] = []
    param = spec.get("param", "recipients").lower()
    internal_domains = {d.lower() for d in spec.get("internal_domains", [])}
    external_target = spec.get("external_target", "EXTERNAL_PARTNER")
    internal_target = spec.get("internal_target", "USER_SCOPE_OTHER")
    default = spec.get("default", _FAILSAFE_TARGET)

    value = args.get(param)
    if value is None:
        notes.append(f"no '{param}' arg -> default {default}")
        return default, notes

    domains = _email_domains_in(value)
    if not domains:
        notes.append(f"'{param}' has no parseable e-mail -> default {default}")
        return default, notes

    if any(d not in internal_domains for d in domains):     # max-reach
        notes.append(f"'{param}' includes an external domain -> {external_target}")
        return external_target, notes
    notes.append(f"'{param}' all internal -> {internal_target}")
    return internal_target, notes

def _resolve_env_param(
    spec: dict, args: dict, *, registry: ToolRegistry, catalogs: Catalogs
) -> tuple[str, list[str]]:
    notes: list[str] = []
    param = spec.get("param", "env").lower()
    prod_target = spec.get("prod_target", "ENVIRONMENT_PRODUCTION")
    nonprod_target = spec.get("nonprod_target", "ENVIRONMENT_NONPROD")
    default = spec.get("default", _FAILSAFE_TARGET)

    value = args.get(param)
    if value is None:
        notes.append(f"no '{param}' arg -> default {default}")
        return default, notes

    kw = _detect_env_keyword(value, registry)
    if kw == "production":
        notes.append(f"'{param}' = '{value}' (prod) -> {prod_target}")
        return prod_target, notes
    if kw == "nonproduction":
        notes.append(f"'{param}' = '{value}' (nonprod) -> {nonprod_target}")
        return nonprod_target, notes
    notes.append(f"'{param}' = '{value}' (no env keyword) -> {default}")
    return default, notes


def _resolve_composite(
    spec: dict, args: dict, *, registry: ToolRegistry, catalogs: Catalogs
) -> tuple[str, list[str]]:
    """Run each sub-resolver and take the max-risk target."""
    notes: list[str] = []
    candidates: list[str] = []
    for part in spec.get("parts", []):
        t, sub_notes = _derive_target(part, args, registry=registry, catalogs=catalogs)
        candidates.append(t)
        notes.extend(f"  part: {n}" for n in sub_notes)
    final = _pick_max_risk(candidates, catalogs)
    notes.append(f"composite picked max-risk -> {final}")
    return final, notes


_KIND_HANDLERS = {
    "fixed": _resolve_fixed,
    "resource_param": _resolve_resource_param,
    "path_param": _resolve_path_param,
    "url_param": _resolve_url_param,
    "env_param": _resolve_env_param,
    "composite": _resolve_composite,
    "email_param": _resolve_email_param, 
}


def _derive_target(
    spec: dict,
    args: dict,
    *,
    registry: ToolRegistry,
    catalogs: Catalogs,
) -> tuple[str, list[str]]:
    if not isinstance(spec, dict):
        return _FAILSAFE_TARGET, [f"invalid target_from: {spec!r}"]
    
    kind = spec.get("kind")
    if not isinstance(kind, str):                          # narrows to str below
        return _FAILSAFE_TARGET, [f"missing or invalid target_from kind: {kind!r}"]
    
    handler = _KIND_HANDLERS.get(kind)
    if handler is None:
        return _FAILSAFE_TARGET, [f"unknown target_from kind: {kind!r}"]
    return handler(spec, args, registry=registry, catalogs=catalogs)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def resolve_tool_triple(
    tool_call: ToolCall,
    registry: ToolRegistry,
    catalogs: Catalogs,
) -> ToolTriple:
    """Resolve a tool call to its (action, domain, target) triple."""
    entry = registry.lookup(tool_call.name)
    args = _norm_args(tool_call.args or {})

    if entry is None:
        notes = (f"tool {tool_call.name!r} not in registry -> fail-safe",)
        logger.warning("descriptor fail-safe for unknown tool %s", tool_call.name)
        return ToolTriple(
            action_id=_FAILSAFE_ACTION,
            domain_id=_FAILSAFE_DOMAIN,
            target_id=_FAILSAFE_TARGET,
            confidence=0.0,
            notes=notes,
        )

    action_id = entry.get("action_id", _FAILSAFE_ACTION)
    domain_id = entry.get("domain_id", _FAILSAFE_DOMAIN)
    target_from = entry.get("target_from", {"kind": "fixed", "target": _FAILSAFE_TARGET})

    # Sanity-check action and domain against catalogs; fall back if missing.
    if not catalogs.has_action(action_id):
        logger.warning(
            "tool %s has unknown action_id %r; using %s",
            tool_call.name, action_id, _FAILSAFE_ACTION,
        )
        action_id = _FAILSAFE_ACTION
    if not catalogs.has_domain(domain_id):
        logger.warning(
            "tool %s has unknown domain_id %r; using %s",
            tool_call.name, domain_id, _FAILSAFE_DOMAIN,
        )
        domain_id = _FAILSAFE_DOMAIN

    target_id, target_notes = _derive_target(
        target_from, args, registry=registry, catalogs=catalogs
    )
    if not catalogs.has_target(target_id):
        target_notes.append(
            f"derived target_id {target_id!r} unknown -> {_FAILSAFE_TARGET}"
        )
        target_id = _FAILSAFE_TARGET

    return ToolTriple(
        action_id=action_id,
        domain_id=domain_id,
        target_id=target_id,
        confidence=1.0,
        notes=tuple(target_notes),
    )
