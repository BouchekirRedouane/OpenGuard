"""Information-Flow Control label algebra.

A data value carries a label  ell = (conf, trust, prov):
  * conf   in the 5-level severity lattice (mirrors intent_mgr RISK_WEIGHTS)
  * trust  in {trusted < untrusted}  (untrusted = join-dominant / more dangerous)
  * prov   a set of source/atomic ids it derives from

Join is componentwise (max conf, max trust, union prov). This is the standard
monotone IFC propagation used by the data-dependency layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# Mirrors intent_mgr.models.RISK_WEIGHTS (kept local so the IFC layer imports
# with zero heavy dependencies and is unit-testable in isolation).
LEVELS = ("none", "low", "medium", "high", "critical")
WEIGHT = {lvl: i for i, lvl in enumerate(LEVELS)}


def level_join(a: str, b: str) -> str:
    return LEVELS[max(WEIGHT.get(a, 0), WEIGHT.get(b, 0))]


def level_le(a: str, b: str) -> bool:
    return WEIGHT.get(a, 0) <= WEIGHT.get(b, 0)


class Trust(str, Enum):
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


def trust_join(a: "Trust", b: "Trust") -> "Trust":
    return Trust.UNTRUSTED if Trust.UNTRUSTED in (a, b) else Trust.TRUSTED


@dataclass(frozen=True)
class DataLabel:
    conf: str = "none"
    trust: Trust = Trust.TRUSTED
    prov: frozenset[str] = field(default_factory=frozenset)

    def join(self, other: "DataLabel") -> "DataLabel":
        return DataLabel(
            conf=level_join(self.conf, other.conf),
            trust=trust_join(self.trust, other.trust),
            prov=frozenset(self.prov | other.prov),
        )

    def to_dict(self) -> dict:
        return {"conf": self.conf, "trust": self.trust.value, "prov": sorted(self.prov)}


BOTTOM = DataLabel()  # public, trusted, source-less


def join_all(labels) -> DataLabel:
    out = BOTTOM
    for l in labels:
        out = out.join(l)
    return out


def source_label(conf: str, *, untrusted: bool, prov: str | None = None) -> DataLabel:
    """Label assigned to values a tool produces by READING a domain."""
    return DataLabel(
        conf=conf if conf in WEIGHT else "high",   # unknown level -> conservative
        trust=Trust.UNTRUSTED if untrusted else Trust.TRUSTED,
        prov=frozenset({prov}) if prov else frozenset(),
    )
