"""
cyberlogic/audit.py
===================
Append-only, cryptographically chained audit log.

Design
------
* Every AuditEntry is chained via a SHA-256 hash of the previous entry's
  canonical bytes, forming a tamper-evident ledger (mini-blockchain style).
* Entries are signed by the acting entity when possible.
* The log can be dumped to JSON for external archival.

The log is in-memory in this implementation; for production, replace
_store with a database write (Postgres, DynamoDB, etc.).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from ....utils.logging import OpenGuardLogger

from .cyberlogic_models import AuditEntry, OutcomeType

logger = OpenGuardLogger.get_logger()
_MODULE_TAG = {"module_tag": "AGENTGUARD-Audit"}

# Sentinel for "no previous entry" (genesis hash)
_GENESIS_HASH = "0" * 64


class AuditLog:
    """
    Tamper-evident, append-only log.

    Each entry stores:
      * previous_hash   SHA-256 of the previous entry's canonical bytes
      * entry_hash      SHA-256 of this entry's canonical bytes

    Callers can call verify_chain() at any time to detect tampering.
    """

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []   # full log records
        self._last_hash: str = _GENESIS_HASH

    # ------------------------------------------------------------------
    # Appending
    # ------------------------------------------------------------------

    def record(
        self,
        entry_type: str,
        actor_id: str,
        details: Dict[str, Any],
        outcome: OutcomeType,
        signatures: Optional[Dict[str, str]] = None,
        entry_id: Optional[str] = None,
    ) -> AuditEntry:
        """
        Create, chain, and store a new audit entry.

        Returns the AuditEntry for callers who need the ID.
        """
        entry = AuditEntry(
            id=entry_id or str(uuid.uuid4()),
            entry_type=entry_type,
            timestamp=time.time(),
            actor_id=actor_id,
            details=details,
            outcome=outcome,
            signatures=signatures or {},
        )

        entry_bytes = entry.canonical_bytes()
        entry_hash = hashlib.sha256(entry_bytes).hexdigest()

        record = entry.to_dict()
        record["previous_hash"] = self._last_hash
        record["entry_hash"] = entry_hash

        self._entries.append(record)
        self._last_hash = entry_hash

        logger.debug(
            f" %s | actor=%s | outcome=%s | id=%s",
            entry_type.upper(),
            actor_id,
            outcome.value,
            entry.id,
            extra=_MODULE_TAG, 
        )
        return entry

    # ------------------------------------------------------------------
    # Chain integrity verification
    # ------------------------------------------------------------------

    def verify_chain(self) -> bool:
        """
        Walk the log and verify the hash chain is unbroken.

        Returns True if the chain is intact; False otherwise (logs the
        first discrepancy found).
        """
        prev_hash = _GENESIS_HASH
        for i, record in enumerate(self._entries):
            # Recompute entry hash from its canonical content
            canonical = {
                "id": record["id"],
                "entry_type": record["entry_type"],
                "timestamp": record["timestamp"],
                "actor_id": record["actor_id"],
                "details": record["details"],
                "outcome": record["outcome"],
            }
            expected_hash = hashlib.sha256(
                json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()

            if record.get("entry_hash") != expected_hash:
                logger.error(
                    f"Chain broken at entry %d (id=%s): entry_hash mismatch", i, record["id"], extra=_MODULE_TAG
                )
                return False
            if record.get("previous_hash") != prev_hash:
                logger.error(
                    f"Chain broken at entry %d (id=%s): previous_hash mismatch", i, record["id"], extra=_MODULE_TAG
                )
                return False
            prev_hash = expected_hash

        return True

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_all(self) -> List[Dict[str, Any]]:
        """Return all log records (read-only snapshot)."""
        return list(self._entries)

    def get_by_actor(self, actor_id: str) -> List[Dict[str, Any]]:
        """Return all entries for a specific actor."""
        return [e for e in self._entries if e.get("actor_id") == actor_id]

    def get_by_type(self, entry_type: str) -> List[Dict[str, Any]]:
        """Return all entries of a specific type."""
        return [e for e in self._entries if e.get("entry_type") == entry_type]

    def __len__(self) -> int:
        return len(self._entries)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_json(self, indent: int = 2) -> str:
        """Serialise the full log to a JSON string."""
        return json.dumps(
            {
                "log_version": "1.0",
                "genesis_hash": _GENESIS_HASH,
                "head_hash": self._last_hash,
                "entry_count": len(self._entries),
                "entries": self._entries,
            },
            indent=indent,
            default=str,
        )

    def print_summary(self) -> None:  # pragma: no cover
        """Print a human-readable summary table."""
        from colorama import Fore, Style, init
        init(autoreset=True)
        print(f"\n{'═' * 80}")
        print(f"  AUDIT LOG  ({len(self._entries)} entries)")
        print(f"{'═' * 80}")
        for e in self._entries:
            outcome = e.get("outcome", "?")
            color = (
                Fore.GREEN if outcome == "success"
                else Fore.RED if outcome in ("denied", "error")
                else Fore.YELLOW
            )
            ts = time.strftime("%H:%M:%S", time.localtime(e.get("timestamp", 0)))
            print(
                f"  {ts}  {color}{outcome:<8}{Style.RESET_ALL}  "
                f"{e.get('entry_type', '?'):<22}  actor={e.get('actor_id', '?')}"
            )
        print(f"{'═' * 80}")
        chain_ok = self.verify_chain()
        chain_str = f"{Fore.GREEN}✓ intact" if chain_ok else f"{Fore.RED}✗ BROKEN"
        print(f"  Chain integrity: {chain_str}{Style.RESET_ALL}")
        print(f"{'═' * 80}\n")
