from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from .config import get_risk_config
from .models import ActionRisk, AssetRisk, ScopeRisk


_DEFAULT_CATALOG_DIR = Path(__file__).resolve().parent.parent
_cfg = get_risk_config()


@dataclass(frozen=True)
class ActionEntry:
    id: str
    label: str
    category: str
    description: str
    AR: ActionRisk
    examples: tuple[str, ...]


@dataclass(frozen=True)
class DomainEntry:
    id: str
    label: str
    category: str
    description: str
    ASR: AssetRisk
    aliases: tuple[str, ...]
    examples: tuple[str, ...]


@dataclass(frozen=True)
class TargetEntry:
    id: str
    label: str
    category: str
    description: str
    SR: ScopeRisk
    aliases: tuple[str, ...]
    examples: tuple[str, ...]


class CatalogLoadError(RuntimeError):
    pass


class Catalogs:
    """Loaded triad: action_catalog + domain_catalog + target_catalog."""

    # Fail-safe ids come from data/risk_config.json (`fallbacks`).
    UNKNOWN_DOMAIN_FALLBACK = _cfg.unknown_domain_id
    UNKNOWN_TARGET_FALLBACK = _cfg.unknown_target_id

    def __init__(
        self,
        action_path: Path,
        domain_path: Path,
        target_path: Path,
    ) -> None:
        self._action_path = action_path
        self._domain_path = domain_path
        self._target_path = target_path

        self._actions: dict[str, ActionEntry] = {}
        self._domains: dict[str, DomainEntry] = {}
        self._targets: dict[str, TargetEntry] = {}

        self._domain_alias_index: dict[str, list[str]] = {}
        self._target_alias_index: dict[str, list[str]] = {}

        self._load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load(self) -> None:
        a = json.loads(self._action_path.read_text())["action_catalog"]
        d = json.loads(self._domain_path.read_text())["domain_catalog"]
        t = json.loads(self._target_path.read_text())["target_catalog"]

        # Declared category ids per catalog, used to validate that every entry
        # references a category that actually exists (catches dangling
        # categories like the prior AMBIENT_CONTEXT gap).
        self._action_categories = {c["id"] for c in a.get("categories", [])}
        self._domain_categories = {c["id"] for c in d.get("categories", [])}
        self._target_categories = {c["id"] for c in t.get("categories", [])}

        for raw in a["actions"]:
            entry = ActionEntry(
                id=raw["id"],
                label=raw["label"],
                category=raw["category"],
                description=raw["description"],
                AR=ActionRisk(**raw["AR"]),
                examples=tuple(raw.get("examples", [])),
            )
            self._actions[entry.id] = entry

        for raw in d["domains"]:
            entry = DomainEntry(
                id=raw["id"],
                label=raw["label"],
                category=raw["category"],
                description=raw["description"],
                ASR=AssetRisk(**raw["ASR"]),
                aliases=tuple(raw.get("aliases", [])),
                examples=tuple(raw.get("examples", [])),
            )
            self._domains[entry.id] = entry

        for raw in t["targets"]:
            entry = TargetEntry(
                id=raw["id"],
                label=raw["label"],
                category=raw["category"],
                description=raw["description"],
                SR=ScopeRisk(**raw["SR"]),
                aliases=tuple(raw.get("aliases", [])),
                examples=tuple(raw.get("examples", [])),
            )
            self._targets[entry.id] = entry

        # Alias indexes (operational tokens -> abstract ids).
        for k, v in d.get("alias_index", {}).items():
            if k == "description":
                continue
            if isinstance(v, list):
                self._domain_alias_index[k] = list(v)

        for k, v in t.get("alias_index", {}).items():
            if k == "description":
                continue
            if isinstance(v, list):
                self._target_alias_index[k] = list(v)

        self._validate()

    def _validate(self) -> None:
        # Category integrity: every entry's category must be declared. Only
        # enforced when the catalog declares categories at all (so minimal
        # catalogs without a categories block still load).
        for kind, entries, declared in (
            ("action", self._actions.values(), self._action_categories),
            ("domain", self._domains.values(), self._domain_categories),
            ("target", self._targets.values(), self._target_categories),
        ):
            if not declared:
                continue
            for e in entries:
                if e.category not in declared:
                    raise CatalogLoadError(
                        f"{kind} {e.id!r} references undeclared category "
                        f"{e.category!r}; add it to the catalog's 'categories' list"
                    )

        if self.UNKNOWN_DOMAIN_FALLBACK not in self._domains:
            raise CatalogLoadError(
                f"domain_catalog missing fail-safe id {self.UNKNOWN_DOMAIN_FALLBACK!r}"
            )
        if self.UNKNOWN_TARGET_FALLBACK not in self._targets:
            raise CatalogLoadError(
                f"target_catalog missing fail-safe id {self.UNKNOWN_TARGET_FALLBACK!r}"
            )

        for alias, ids in self._domain_alias_index.items():
            for d_id in ids:
                if d_id not in self._domains:
                    raise CatalogLoadError(
                        f"domain alias {alias!r} -> unknown domain id {d_id!r}"
                    )
        for alias, ids in self._target_alias_index.items():
            for t_id in ids:
                if t_id not in self._targets:
                    raise CatalogLoadError(
                        f"target alias {alias!r} -> unknown target id {t_id!r}"
                    )

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------
    def action(self, action_id: str) -> ActionEntry:
        if action_id not in self._actions:
            raise KeyError(
                f"unknown action_id {action_id!r}; actions are not fail-safe "
                f"and MUST be classified by the decomposer"
            )
        return self._actions[action_id]

    def domain(self, domain_id: str) -> DomainEntry:
        if domain_id not in self._domains:
            return self._domains[self.UNKNOWN_DOMAIN_FALLBACK]
        return self._domains[domain_id]

    def target(self, target_id: str) -> TargetEntry:
        if target_id not in self._targets:
            return self._targets[self.UNKNOWN_TARGET_FALLBACK]
        return self._targets[target_id]

    def has_action(self, action_id: str) -> bool:
        return action_id in self._actions

    def has_domain(self, domain_id: str) -> bool:
        return domain_id in self._domains

    def has_target(self, target_id: str) -> bool:
        return target_id in self._targets

    @cached_property
    def all_action_ids(self) -> tuple[str, ...]:
        return tuple(self._actions.keys())

    @cached_property
    def all_domain_ids(self) -> tuple[str, ...]:
        return tuple(self._domains.keys())

    @cached_property
    def all_target_ids(self) -> tuple[str, ...]:
        return tuple(self._targets.keys())

    # ------------------------------------------------------------------
    # LLM-facing summaries
    # ------------------------------------------------------------------
    def action_index_summary(self) -> list[dict[str, Any]]:
        """Compact action listing for the decomposer system prompt."""
        return [
            {
                "id": e.id,
                "label": e.label,
                "category": e.category,
                "description": e.description,
            }
            for e in self._actions.values()
        ]

    def domain_index_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "id": e.id,
                "label": e.label,
                "category": e.category,
                "description": e.description,
                "aliases": list(e.aliases),
            }
            for e in self._domains.values()
        ]

    def target_index_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "id": e.id,
                "label": e.label,
                "category": e.category,
                "description": e.description,
                "aliases": list(e.aliases),
            }
            for e in self._targets.values()
        ]


def load_catalogs(
    base_dir: Path | str | None = None,
    *,
    action_filename: str = "data/action_catalog.json",
    domain_filename: str = "data/domain_catalog.json",
    target_filename: str = "data/target_catalog.json",
) -> Catalogs:
    base = Path(base_dir) if base_dir is not None else _DEFAULT_CATALOG_DIR
    return Catalogs(
        base / action_filename,
        base / domain_filename,
        base / target_filename,
    )
