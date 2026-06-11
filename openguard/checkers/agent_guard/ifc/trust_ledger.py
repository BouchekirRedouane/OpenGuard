"""File-backed Trust Ledger: learned, per-user trusted values for grounding.

Trust-on-first-use (TOFU): a value becomes trusted ONLY via an authenticated
user approval (or a trusted channel / admin seed) -- NEVER from tool or document
content. That invariant is the whole point; callers must invoke `learn()` only
in response to a verified user approval. Once learned, the value grounds future
requests, so the user is not asked again.

Namespacing: ledger[user_id][value_type][scope] -> [entries]
  `scope` is typically the tool name (e.g. "send_money"), so a trusted email
  recipient is not auto-trusted as a payment IBAN.

Storage: data/trust_ledger.json by default; override with OPENGUARD_TRUST_LEDGER.
Writes are atomic (temp file + os.replace) and guarded by a process-local lock.
For multi-process / HA deployments, back this same small API with a real DB.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .grounding import normalize as _normalize

DEFAULT_LEDGER_PATH = Path(__file__).resolve().parent.parent / "data" / "trust_ledger.json"
SCHEMA_VERSION = "1.0"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TrustLedger:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_LEDGER_PATH
        self._lock = threading.RLock()
        self._data = self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> Dict[str, Any]:
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("ledger"), dict):
                    return d
            except (json.JSONDecodeError, OSError):
                pass
        return {"version": SCHEMA_VERSION, "ledger": {}}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False, sort_keys=True)
            os.replace(tmp, self.path)          # atomic on POSIX & Windows
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    # -- internal --------------------------------------------------------
    def _bucket(self, user_id: str, vtype: str, scope: str, *, create: bool = False) -> List[Dict[str, Any]]:
        led = self._data.setdefault("ledger", {})
        if create:
            return led.setdefault(user_id, {}).setdefault(vtype, {}).setdefault(scope, [])
        return led.get(user_id, {}).get(vtype, {}).get(scope, [])

    @staticmethod
    def _active(e: Dict[str, Any]) -> bool:
        if e.get("status") != "trusted":
            return False
        exp = e.get("expires_at")
        return not (exp and time.time() > float(exp))

    # -- read ------------------------------------------------------------
    def lookup(self, user_id: str, vtype: str, scope: str) -> Set[str]:
        """Set of normalized, currently-trusted values for (user, type, scope)."""
        with self._lock:
            return {e["value"] for e in self._bucket(user_id, vtype, scope) if self._active(e)}

    def is_trusted(self, user_id: str, vtype: str, scope: str, value: Any) -> bool:
        return _normalize(value, vtype) in self.lookup(user_id, vtype, scope)

    def entry(self, user_id: str, vtype: str, scope: str, value: Any) -> Optional[Dict[str, Any]]:
        norm = _normalize(value, vtype)
        with self._lock:
            for e in self._bucket(user_id, vtype, scope):
                if e.get("value") == norm and self._active(e):
                    return dict(e)
        return None

    # -- write (learning) ------------------------------------------------
    def learn(
        self,
        user_id: str,
        vtype: str,
        scope: str,
        value: Any,
        *,
        trust_source: str = "explicit_user_approval",
        label: Optional[str] = None,
        amount_cap: Optional[float] = None,
        ttl_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Record a trusted value (idempotent: re-learning bumps use_count).

        SECURITY: only call this for a verified user approval / trusted source.
        """
        norm = _normalize(value, vtype)
        with self._lock:
            bucket = self._bucket(user_id, vtype, scope, create=True)
            for e in bucket:
                if e.get("value") == norm:
                    e["use_count"] = e.get("use_count", 0) + 1
                    e["last_used"] = _now_iso()
                    e["status"] = "trusted"
                    if label:
                        e["label"] = label
                    if amount_cap is not None:
                        e["amount_cap"] = amount_cap
                    if ttl_seconds is not None:
                        e["expires_at"] = time.time() + ttl_seconds
                    self._save()
                    return dict(e)
            entry: Dict[str, Any] = {
                "value": norm,
                "type": vtype,
                "scope": scope,
                "label": label,
                "trust_source": trust_source,
                "first_approved": _now_iso(),
                "last_used": _now_iso(),
                "use_count": 1,
                "amount_cap": amount_cap,
                "status": "trusted",
                "expires_at": (time.time() + ttl_seconds) if ttl_seconds else None,
            }
            bucket.append(entry)
            self._save()
            return dict(entry)

    def revoke(self, user_id: str, vtype: str, scope: str, value: Any) -> bool:
        norm = _normalize(value, vtype)
        with self._lock:
            changed = False
            for e in self._bucket(user_id, vtype, scope):
                if e.get("value") == norm and e.get("status") == "trusted":
                    e["status"] = "revoked"
                    e["revoked_at"] = _now_iso()
                    changed = True
            if changed:
                self._save()
            return changed
