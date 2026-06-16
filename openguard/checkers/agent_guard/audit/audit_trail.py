"""Signed, hash-chained audit trail for user <-> AgentGuard interactions.

Every interaction event (policy generation, per-call decision, user approval,
trust learning, re-decomposition, ...) is appended as a record that is:
  * HASH-CHAINED  -- each record carries prev_hash + its own SHA-256 hash over a
                     canonical encoding, so any tampering/reordering is detected;
  * SIGNED        -- the record hash is signed with a cyberlogic key (Ed25519)
                     via an injected sign function, binding it to AgentGuard;
  * VERIFIABLE    -- verify() re-derives the chain and checks every signature.

The module is STDLIB-ONLY for hashing (so the admin app can verify the chain
without the `cryptography` package); signing/verification are injected
callables (AgentGuard passes its principal's sign + crypto.verify). Records are
persisted append-only as JSON Lines.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

GENESIS = "GENESIS"
_BODY_KEYS = ("seq", "ts", "event_type", "actor", "payload", "prev_hash", "signer")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canonical(d: Dict[str, Any]) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class AuditTrail:
    def __init__(
        self,
        path: str | Path,
        *,
        sign_fn: Optional[Callable[[bytes], str]] = None,      # bytes -> hex signature
        verify_fn: Optional[Callable[[str, bytes, str], bool]] = None,  # (pubkey, msg, sig) -> bool
        public_key_hex: str = "",
        signer_id: str = "agentguard",
    ) -> None:
        self.path = Path(path)
        self.sign_fn = sign_fn
        self.verify_fn = verify_fn
        self.public_key_hex = public_key_hex
        self.signer_id = signer_id
        self._records: List[Dict[str, Any]] = self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return recs

    def _append(self, rec: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # -- write -----------------------------------------------------------
    def record(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        actor: Optional[str] = None,
        ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Append a signed, chained record. Never raises (audit must not break
        the request path)."""
        try:
            body = {
                "seq": len(self._records),
                "ts": time.time() if ts is None else ts,
                "event_type": event_type,
                "actor": actor or self.signer_id,
                "payload": payload,
                "prev_hash": self._records[-1]["hash"] if self._records else GENESIS,
                "signer": self.signer_id,
            }
            rec_hash = _sha256(_canonical(body))
            signature = ""
            if self.sign_fn is not None:
                try:
                    signature = self.sign_fn(rec_hash.encode("utf-8"))
                except Exception:
                    signature = ""
            rec = dict(body)
            rec["hash"] = rec_hash
            rec["signature"] = signature
            self._records.append(rec)
            self._append(rec)
            return rec
        except Exception:
            return {}

    # -- verify ----------------------------------------------------------
    def verify(self, *, check_signatures: bool = True) -> Dict[str, Any]:
        """Re-derive the chain and (optionally) check signatures."""
        broken: List[Dict[str, Any]] = []
        prev = GENESIS
        for i, rec in enumerate(self._records):
            body = {k: rec.get(k) for k in _BODY_KEYS}
            if _sha256(_canonical(body)) != rec.get("hash"):
                broken.append({"seq": i, "reason": "hash mismatch (record tampered)"})
            if rec.get("prev_hash") != prev:
                broken.append({"seq": i, "reason": "broken chain link (insert/reorder/delete)"})
            if (check_signatures and self.verify_fn is not None
                    and self.public_key_hex and rec.get("signature")):
                ok = False
                try:
                    ok = self.verify_fn(self.public_key_hex,
                                        str(rec.get("hash")).encode("utf-8"),
                                        rec["signature"])
                except Exception:
                    ok = False
                if not ok:
                    broken.append({"seq": i, "reason": "invalid signature"})
            prev = rec.get("hash")
        return {"ok": not broken, "count": len(self._records), "broken": broken}

    def records(self) -> List[Dict[str, Any]]:
        return list(self._records)
