"""
Guard: the set of constraint kinds registered in Python MUST equal the
set of kinds the Rego dispatch table implements. Drift between the two
silently makes constraints unenforceable.
"""
import re
from pathlib import Path

from openguard.checkers.agent_guard.policy.constraint_registry import (
    CONSTRAINT_REGISTRY,
)


def _rego_kinds() -> set[str]:
    rego = (
        Path(__file__).resolve().parents[1]
        / "openguard" / "checkers" / "agent_guard"
        / "data" / "rules.rego"
    ).read_text(encoding="utf-8")
    # Matches: c.kind == "X"
    return set(re.findall(r'c\.kind\s*==\s*"([^"]+)"', rego))


def test_registry_matches_rego_dispatch():
    registry_kinds = set(CONSTRAINT_REGISTRY.keys())
    rego_kinds = _rego_kinds()

    missing_in_rego = registry_kinds - rego_kinds
    missing_in_registry = rego_kinds - registry_kinds

    assert not missing_in_rego, (
        f"Registered kinds with no Rego dispatch alternative: "
        f"{sorted(missing_in_rego)}. Add a `constraint_satisfied(c) if "
        f"c.kind == ...` block in data/rules.rego, or remove the kind "
        f"from constraint_registry.py."
    )
    assert not missing_in_registry, (
        f"Rego implements kinds not in the registry: "
        f"{sorted(missing_in_registry)}. Add a ConstraintKind to "
        f"constraint_registry.py, or remove the Rego alternative."
    )