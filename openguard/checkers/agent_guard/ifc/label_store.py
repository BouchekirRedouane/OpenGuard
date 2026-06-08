"""Per-session label store (caller-owned session state, like ToolTracker).

Holds:
  * labeled values produced by tool reads/outputs (for value-level taint)
  * a session high-water label (for Phase-1 coarse taint)

Value matching is bidirectional substring overlap with a minimum length, so it
detects both "this arg is a piece of a sensitive output" and "this outbound
body contains a sensitive value". It is best-effort (Phase 2): transformations
/ encodings can defeat it (see the design note's limitations).
"""
from __future__ import annotations

from .labels import BOTTOM, DataLabel

MIN_MATCH = 4  # ignore overlaps shorter than this to reduce false positives


def _norm(value) -> str:
    return str(value).strip()


class LabelStore:
    def __init__(self) -> None:
        self._values: list[tuple[str, DataLabel]] = []   # (value_text, label)
        self.session: DataLabel = BOTTOM

    # -- writes ----------------------------------------------------------
    def record(self, value, label: DataLabel) -> None:
        """Store a labeled value and fold it into the session high-water."""
        text = _norm(value)
        if len(text) >= MIN_MATCH:
            self._values.append((text, label))
        self.session = self.session.join(label)

    # -- reads -----------------------------------------------------------
    def match(self, value) -> DataLabel:
        """Join of labels of every stored value that overlaps `value`."""
        text = _norm(value)
        out = BOTTOM
        if len(text) < MIN_MATCH:
            return out
        for stored, label in self._values:
            if len(stored) < MIN_MATCH:
                continue
            if stored in text or text in stored:
                out = out.join(label)
        return out

    def __len__(self) -> int:
        return len(self._values)
