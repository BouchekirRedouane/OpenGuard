"""Runtime risk-engine configuration loader.

Single source of truth for every tunable input that used to be hardcoded
across the intent-risk and policy modules (dimension lists, the risk scale,
synergy rules, compound-amplification action classes, relevance/retrieval
knobs, context-risk tables, auxiliary admission and fail-safe ids).

All of it lives in ``data/risk_config.json`` so it can be customized WITHOUT
editing source. This module loads that file exactly once (cached), strips
documentation keys, validates the internal invariants the engine relies on,
and exposes typed accessors.

Design notes:
  - This module has NO dependency on the pydantic models, the catalogs, or
    any other intent_mgr module, so it can be imported from anywhere
    (including ``models``) without an import cycle.
  - Cross-file invariants that need the catalogs (e.g. "every action id in a
    compound set exists in action_catalog.json") are checked lazily by
    :meth:`RiskConfig.validate_against_catalogs`, which the pipeline calls
    once the catalogs are loaded.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "risk_config.json"
)


class RiskConfigError(RuntimeError):
    """Raised when risk_config.json is missing or internally inconsistent."""


def _strip_docs(value: Any) -> Any:
    """Recursively drop documentation-only keys (leading underscore)."""
    if isinstance(value, dict):
        return {
            k: _strip_docs(v)
            for k, v in value.items()
            if not (isinstance(k, str) and k.startswith("_"))
        }
    if isinstance(value, list):
        return [_strip_docs(v) for v in value]
    return value


@dataclass(frozen=True)
class SynergyPair:
    """One cross-axis synergy rule: (first_dim, second_dim, audit_label)."""

    a: str
    b: str
    label: str


class RiskConfig:
    """Parsed, validated view over ``risk_config.json``.

    Construct via :func:`get_risk_config` (cached singleton). Direct
    construction is supported for tests that want to point at an alternate
    config file.
    """

    def __init__(self, raw: dict[str, Any], *, source: Path | str = "<memory>") -> None:
        self._raw = _strip_docs(raw)
        self._source = str(source)
        self._validate()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @classmethod
    def from_path(cls, path: Path | str) -> "RiskConfig":
        p = Path(path)
        try:
            raw = json.loads(p.read_text())
        except FileNotFoundError as exc:
            raise RiskConfigError(f"risk config not found at {p}") from exc
        except json.JSONDecodeError as exc:
            raise RiskConfigError(f"risk config at {p} is not valid JSON: {exc}") from exc
        return cls(raw, source=p)

    def _section(self, name: str) -> dict[str, Any]:
        section = self._raw.get(name)
        if not isinstance(section, dict):
            raise RiskConfigError(f"{self._source}: missing or malformed section {name!r}")
        return section

    # ------------------------------------------------------------------
    # Risk scale
    # ------------------------------------------------------------------
    @property
    def levels(self) -> tuple[str, ...]:
        return tuple(self._section("risk_scale")["levels"])

    @property
    def risk_weights(self) -> dict[str, int]:
        return {k: int(v) for k, v in self._section("risk_scale")["numeric_weights"].items()}

    @property
    def weight_to_level(self) -> dict[int, str]:
        return {v: k for k, v in self.risk_weights.items()}

    # ------------------------------------------------------------------
    # Dimensions
    # ------------------------------------------------------------------
    @property
    def action_dims(self) -> tuple[str, ...]:
        return tuple(self._section("dimensions")["action_risk"])

    @property
    def asset_dims(self) -> tuple[str, ...]:
        return tuple(self._section("dimensions")["asset_risk"])

    @property
    def scope_dims(self) -> tuple[str, ...]:
        return tuple(self._section("dimensions")["scope_risk"])

    @property
    def envelope_breakdown(self) -> tuple[str, ...]:
        return tuple(self._section("dimensions")["envelope_breakdown"])

    # ------------------------------------------------------------------
    # STRIDE
    # ------------------------------------------------------------------
    @property
    def stride_tags(self) -> frozenset[str]:
        return frozenset(self._section("stride")["tags"])

    @property
    def stride_to_asset_dimension(self) -> dict[str, str]:
        return dict(self._section("stride")["tag_to_asset_dimension"])

    # ------------------------------------------------------------------
    # Action projection
    # ------------------------------------------------------------------
    @property
    def projection_normalization_divisor(self) -> float:
        return float(self._section("action_projection")["normalization_divisor"])

    @property
    def projection_mutation_availability_factor(self) -> float:
        return float(self._section("action_projection")["mutation_availability_factor"])

    @property
    def projection_always_on_floor(self) -> dict[str, float]:
        return {
            k: float(v)
            for k, v in self._section("action_projection")["always_on_floor"].items()
        }

    # ------------------------------------------------------------------
    # Synergy
    # ------------------------------------------------------------------
    @property
    def synergy_activation_threshold(self) -> float:
        return float(self._section("synergy")["activation_threshold"])

    @property
    def synergy_pivot(self) -> float:
        return float(self._section("synergy")["pivot"])

    @property
    def synergy_bonus_scale(self) -> float:
        return float(self._section("synergy")["bonus_scale"])

    @property
    def synergy_bonus_offset(self) -> float:
        return float(self._section("synergy")["bonus_offset"])

    @property
    def synergy_bonus_cap(self) -> float:
        return float(self._section("synergy")["bonus_cap"])

    def _pairs(self, key: str) -> tuple[SynergyPair, ...]:
        return tuple(SynergyPair(a, b, label) for a, b, label in self._section("synergy")[key])

    @property
    def synergy_pairs_action_asset(self) -> tuple[SynergyPair, ...]:
        return self._pairs("pairs_action_asset")

    @property
    def synergy_pairs_action_scope(self) -> tuple[SynergyPair, ...]:
        return self._pairs("pairs_action_scope")

    @property
    def synergy_pairs_asset_scope(self) -> tuple[SynergyPair, ...]:
        return self._pairs("pairs_asset_scope")

    # ------------------------------------------------------------------
    # Compound amplification action classes
    # ------------------------------------------------------------------
    def _action_set(self, key: str) -> frozenset[str]:
        return frozenset(self._section("compound_amplification")[key])

    @property
    def read_actions(self) -> frozenset[str]:
        return self._action_set("read_actions")

    @property
    def egress_actions(self) -> frozenset[str]:
        return self._action_set("egress_actions")

    @property
    def privilege_raising_actions(self) -> frozenset[str]:
        return self._action_set("privilege_raising_actions")

    @property
    def mutating_actions(self) -> frozenset[str]:
        return self._action_set("mutating_actions")

    @property
    def build_actions(self) -> frozenset[str]:
        return self._action_set("build_actions")

    @property
    def deploy_actions(self) -> frozenset[str]:
        return self._action_set("deploy_actions")

    @property
    def decrypt_actions(self) -> frozenset[str]:
        return self._action_set("decrypt_actions")

    @property
    def trust_breaking_actions(self) -> frozenset[str]:
        return self._action_set("trust_breaking_actions")

    # ------------------------------------------------------------------
    # Relevance
    # ------------------------------------------------------------------
    @property
    def relevance_top_k(self) -> dict[str, int]:
        return {k: int(v) for k, v in self._section("relevance")["top_k"].items()}

    @property
    def strict_action_categories(self) -> frozenset[str]:
        return frozenset(self._section("relevance")["strict_action_categories"])

    @property
    def strict_domains(self) -> frozenset[str]:
        return frozenset(self._section("relevance")["strict_domains"])

    @property
    def strict_targets(self) -> frozenset[str]:
        return frozenset(self._section("relevance")["strict_targets"])

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    @property
    def retrieval_embed_model(self) -> str:
        return str(self._section("retrieval")["embed_model"])

    @property
    def retrieval_top_k(self) -> dict[str, int]:
        return {k: int(v) for k, v in self._section("retrieval")["top_k"].items()}

    @property
    def retrieval_floor_actions(self) -> frozenset[str]:
        return frozenset(self._section("retrieval")["danger_floor"]["actions"])

    @property
    def retrieval_floor_domains(self) -> frozenset[str]:
        return frozenset(self._section("retrieval")["danger_floor"]["domains"])

    @property
    def retrieval_floor_targets(self) -> frozenset[str]:
        return frozenset(self._section("retrieval")["danger_floor"]["targets"])

    # ------------------------------------------------------------------
    # Context risk
    # ------------------------------------------------------------------
    @property
    def production_environment_label(self) -> str:
        return str(self._section("context_risk")["production_environment_label"])

    @property
    def production_roles(self) -> frozenset[str]:
        return frozenset(self._section("context_risk")["production_roles"])

    @property
    def anonymous_actors(self) -> frozenset[str]:
        return frozenset(self._section("context_risk")["anonymous_actors"])

    # ------------------------------------------------------------------
    # Auxiliary admission
    # ------------------------------------------------------------------
    @property
    def auxiliary_admission(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._section("auxiliary_admission").items()}

    # ------------------------------------------------------------------
    # Fail-safe ids
    # ------------------------------------------------------------------
    @property
    def unknown_domain_id(self) -> str:
        return str(self._section("fallbacks")["unknown_domain"])

    @property
    def unknown_target_id(self) -> str:
        return str(self._section("fallbacks")["unknown_target"])

    @property
    def failsafe_action_id(self) -> str:
        return str(self._section("fallbacks")["failsafe_action"])

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _validate(self) -> None:
        levels = self.levels
        weights = self.risk_weights
        if len(levels) < 2:
            raise RiskConfigError(f"{self._source}: risk_scale.levels needs >= 2 levels")
        if set(weights) != set(levels):
            raise RiskConfigError(
                f"{self._source}: risk_scale.numeric_weights keys {sorted(weights)} "
                f"must match levels {list(levels)}"
            )
        ordered = [weights[l] for l in levels]
        if ordered != sorted(set(ordered)) or len(set(ordered)) != len(ordered):
            raise RiskConfigError(
                f"{self._source}: numeric_weights must be strictly increasing "
                f"in level order; got {dict(zip(levels, ordered))}"
            )

        asset = set(self.asset_dims)
        scope = set(self.scope_dims)
        action = set(self.action_dims)

        for dim in self.stride_to_asset_dimension.values():
            if dim not in asset:
                raise RiskConfigError(
                    f"{self._source}: stride.tag_to_asset_dimension targets "
                    f"unknown asset dimension {dim!r}"
                )
        for dim in self.projection_always_on_floor:
            if dim not in asset:
                raise RiskConfigError(
                    f"{self._source}: action_projection.always_on_floor references "
                    f"unknown asset dimension {dim!r}"
                )

        self._validate_pairs("pairs_action_asset", action, asset)
        self._validate_pairs("pairs_action_scope", action, scope)
        self._validate_pairs("pairs_asset_scope", asset, scope)

    def _validate_pairs(self, key: str, first: set[str], second: set[str]) -> None:
        for pair in self._pairs(key):
            if pair.a not in first:
                raise RiskConfigError(
                    f"{self._source}: synergy.{key} pair {pair.label!r} first dim "
                    f"{pair.a!r} not a valid dimension"
                )
            if pair.b not in second:
                raise RiskConfigError(
                    f"{self._source}: synergy.{key} pair {pair.label!r} second dim "
                    f"{pair.b!r} not a valid dimension"
                )

    def validate_against_catalogs(self, catalogs: Any) -> None:
        """Warn (don't fail) when configured ids are absent from the catalogs.

        Called once by the pipeline after catalogs load. Missing ids are a
        soft error: a stale/early catalog still loads, but the operator is
        told which configured ids can never match.
        """
        domain_ok = getattr(catalogs, "has_domain", None)
        target_ok = getattr(catalogs, "has_target", None)
        action_ok = getattr(catalogs, "has_action", None)

        if callable(domain_ok):
            if not domain_ok(self.unknown_domain_id):
                raise RiskConfigError(
                    f"fallbacks.unknown_domain {self.unknown_domain_id!r} "
                    f"is not present in domain_catalog.json"
                )
            for group in ("strict_domains", "retrieval_floor_domains"):
                for d in getattr(self, group):
                    if not domain_ok(d):
                        logger.warning("risk_config: %s references unknown domain id %r", group, d)
            for d in self.auxiliary_admission.get("always_public_domains", []):
                if not domain_ok(d):
                    logger.warning("risk_config: auxiliary_admission unknown domain id %r", d)

        if callable(target_ok):
            if not target_ok(self.unknown_target_id):
                raise RiskConfigError(
                    f"fallbacks.unknown_target {self.unknown_target_id!r} "
                    f"is not present in target_catalog.json"
                )
            for t in self.strict_targets | self.retrieval_floor_targets:
                if not target_ok(t):
                    logger.warning("risk_config: strict/floor references unknown target id %r", t)

        if callable(action_ok):
            configured_actions = (
                self.read_actions | self.egress_actions | self.privilege_raising_actions
                | self.mutating_actions | self.build_actions | self.deploy_actions
                | self.decrypt_actions | self.trust_breaking_actions
                | self.retrieval_floor_actions
            )
            for a in configured_actions:
                if not action_ok(a):
                    logger.warning("risk_config: configured action id %r absent from action_catalog.json", a)


@lru_cache(maxsize=1)
def get_risk_config() -> RiskConfig:
    """Return the process-wide cached RiskConfig loaded from the default path."""
    return RiskConfig.from_path(_DEFAULT_CONFIG_PATH)
