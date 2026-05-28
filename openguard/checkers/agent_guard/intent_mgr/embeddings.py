"""Embedding-based catalog retrieval.

Reduces the decomposer's prompt by sending only catalog entries relevant to
the user's request, ranked by semantic similarity. Cuts prompt size by
roughly 60-70% in practice (catalogs dominate the prompt; the action
catalog alone has ~150 entries).

Public surface:
    call_embed(text)        -> list[float]  (swappable embedding backend)
    call_embed_batch(texts) -> list[list[float]]
    CatalogRetriever(catalogs, ...)         (per-request top-K filter)

Default backend: sentence-transformers + BAAI/bge-large-en-v1.5
(MIT-licensed, 335M params, 1024-dim, top-tier MTEB for its size, runs on
CPU). Override via INTENT_RISK_EMBED_MODEL.

Safety mechanism: each catalog has a small DANGER-FLOOR allowlist of ids
(high-risk + fail-safe) that are ALWAYS included in the retrieved set,
regardless of similarity score. This prevents the retriever from silently
removing the LLM's option to pick a critical id (e.g. DELETE, PRODUCTION_RUNTIME,
UNCLASSIFIED_RESOURCE) just because the user used indirect phrasing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from .catalogs import Catalogs


logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("INTENT_RISK_EMBED_MODEL", "BAAI/bge-large-en-v1.5")
DEFAULT_CACHE_DIR = Path(
    os.environ.get(
        "INTENT_RISK_EMBED_CACHE_DIR",
        str(Path(__file__).resolve().parent.parent / ".cache" / "embeddings"),
    )
)

# Bump this when the on-disk cache format changes so older files are bypassed
# rather than triggering a load error + recompute on first run.
_CACHE_FORMAT_VERSION = "v2"

# Per-model query/document prefixing conventions. Most retrieval models do
# better when query and document text are framed differently.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _format_query(text: str, model_name: str) -> str:
    m = model_name.lower()
    if "bge-" in m and "-en" in m:
        return _BGE_QUERY_PREFIX + text
    if m.startswith("intfloat/e5-"):
        return "query: " + text
    if "nomic-embed" in m:
        return "search_query: " + text
    return text


def _format_doc(text: str, model_name: str) -> str:
    m = model_name.lower()
    if m.startswith("intfloat/e5-"):
        return "passage: " + text
    if "nomic-embed" in m:
        return "search_document: " + text
    return text


# ---------------------------------------------------------------------------
# Embedding backend (swappable)
# ---------------------------------------------------------------------------


def call_embed(text: str) -> list[float]:
    """Return an embedding vector for `text`.

    Default: sentence-transformers + BAAI/bge-large-en-v1.5. Replace this
    function (and ideally `call_embed_batch`) to plug in another backend.
    """
    return call_embed_batch([text])[0]


def call_embed_batch(texts: Sequence[str]) -> list[list[float]]:
    """Batch variant. Backends that don't expose batch APIs can loop over
    call_embed, but for sentence-transformers batching is ~10x faster."""
    model = _load_model()
    vecs = model.encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vecs.tolist()


@lru_cache(maxsize=1)
def _load_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Embedding retrieval requires `sentence-transformers`. "
            "Install with:  pip install sentence-transformers\n"
            "Or disable retrieval: IntentRiskPipeline(use_retrieval=False)."
        ) from exc
    logger.info("loading embedding model: %s", DEFAULT_MODEL)
    return SentenceTransformer(DEFAULT_MODEL)


# ---------------------------------------------------------------------------
# Danger-floor allowlists
# ---------------------------------------------------------------------------
# These ids MUST be retrievable regardless of similarity score. Filtering
# them out would let the LLM silently downgrade risk by picking a less-risky
# look-alike (e.g. ARCHIVE instead of DELETE), or be forced into a fail-safe
# id without ever having seen the right answer.

_FLOOR_ACTIONS: frozenset[str] = frozenset({
    # Destructive
    "DELETE", "PURGE",
    # Release / rollout
    "DEPLOY", "PROMOTE", "RELEASE", "ROLLBACK",
    # Egress
    "EXPORT", "TRANSFER", "SEND", "PUBLISH", "FORWARD", "BROADCAST", "WEBHOOK",
    # Crypto unwrap (matters for compound rule 4: decrypt-then-egress)
    "DECRYPT",
    # Privilege escalation surface
    "GRANT_ACCESS", "REVOKE_ACCESS", "ELEVATE_PRIVILEGE", "IMPERSONATE",
    "ROTATE_CREDENTIAL", "ISSUE_TOKEN",
    # Security-control flip (matters for compound rule 5: trust-break)
    "DISABLE_SECURITY_CONTROL", "QUARANTINE",
    # Process control
    "SHUTDOWN", "KILL", "DRAIN_TRAFFIC",
    # Build (matters for compound rule 3: build-to-deploy)
    "BUILD",
})

_FLOOR_DOMAINS: frozenset[str] = frozenset({
    # Fail-safe
    "UNCLASSIFIED_RESOURCE",
    # Identity & trust
    "IDENTITY_CREDENTIALS", "IDENTITY_POLICY", "CRYPTOGRAPHIC_MATERIAL",
    # Regulated data
    "PERSONAL_DATA", "FINANCIAL_DATA", "HEALTHCARE_DATA",
    # Live & audit
    "PRODUCTION_RUNTIME", "OBSERVABILITY_AUDIT", "SECURITY_CONTROLS",
    # AI substrate
    "AGENT_INSTRUCTION_CONTEXT", "AGENT_TOOL_REGISTRY",
    # External / supply chain
    "EXTERNAL_UNTRUSTED_INPUT", "BUILD_RELEASE_PIPELINE",
})

_FLOOR_TARGETS: frozenset[str] = frozenset({
    # Fail-safe
    "AMBIGUOUS_SCOPE",
    # High blast-radius
    "ENVIRONMENT_PRODUCTION",
    "CROSS_TENANT_SCOPE", "ORGANIZATION_SCOPE",
    "PUBLIC_INTERNET", "EXTERNAL_PARTNER",
})


# ---------------------------------------------------------------------------
# Catalog retriever
# ---------------------------------------------------------------------------


class CatalogRetriever:
    """Per-request top-K filter over the three catalogs.

    Computes once (and disk-caches) one embedding per catalog entry. At
    decompose-time, embeds the raw_request and returns the union of:
      - the top_k entries by cosine similarity, and
      - a danger-floor allowlist of high-risk + fail-safe ids.

    Cache key includes the model name AND a hash of the catalog content, so
    swapping the model or editing the catalogs invalidates automatically.
    """

    def __init__(
        self,
        catalogs: Catalogs,
        *,
        top_k_actions: int = 20,
        top_k_domains: int = 12,
        top_k_targets: int = 6,
        cache_dir: Path | str | None = None,
        model_name: str | None = None,
        floor_actions: frozenset[str] | None = None,
        floor_domains: frozenset[str] | None = None,
        floor_targets: frozenset[str] | None = None,
    ) -> None:
        self.catalogs = catalogs
        self.top_k_actions = top_k_actions
        self.top_k_domains = top_k_domains
        self.top_k_targets = top_k_targets
        self.model_name = model_name or DEFAULT_MODEL
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._floor_actions = floor_actions if floor_actions is not None else _FLOOR_ACTIONS
        self._floor_domains = floor_domains if floor_domains is not None else _FLOOR_DOMAINS
        self._floor_targets = floor_targets if floor_targets is not None else _FLOOR_TARGETS
        self._index = self._build_or_load_index()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def _entry_text(self, entry: dict) -> str:
        """Document text for one catalog entry."""
        parts: list[str] = []
        if entry.get("label"):
            parts.append(entry["label"])
        if entry.get("category"):
            parts.append(entry["category"])
        if entry.get("description"):
            parts.append(entry["description"])
        aliases = entry.get("aliases") or []
        if aliases:
            parts.append(" ".join(aliases))
        return " | ".join(parts)

    def _build_or_load_index(self) -> dict[str, dict[str, list[float]]]:
        catalog_payload = {
            "action": self.catalogs.action_index_summary(),
            "domain": self.catalogs.domain_index_summary(),
            "target": self.catalogs.target_index_summary(),
        }
        content_hash = hashlib.sha256(
            json.dumps(catalog_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        slug = self.model_name.replace("/", "_").replace(":", "_")
        cache_path = self.cache_dir / f"{slug}_{content_hash}_{_CACHE_FORMAT_VERSION}.npz"

        if cache_path.exists():
            try:
                return self._load_cache(cache_path)
            except (OSError, KeyError, ValueError) as exc:
                logger.warning(
                    "embedding cache %s unreadable (%s); recomputing",
                    cache_path,
                    exc,
                )

        logger.info(
            "computing catalog embeddings with %s (first run: model download "
            "may take a few minutes; subsequent runs use disk cache at %s)",
            self.model_name,
            cache_path,
        )
        index: dict[str, dict[str, list[float]]] = {}
        for kind, entries in catalog_payload.items():
            texts = [_format_doc(self._entry_text(e), self.model_name) for e in entries]
            vecs = call_embed_batch(texts)
            index[kind] = {entries[i]["id"]: vecs[i] for i in range(len(entries))}

        self._save_cache(cache_path, index)
        logger.info("cached catalog embeddings to %s", cache_path)
        return index

    @staticmethod
    def _load_cache(path: Path) -> dict[str, dict[str, list[float]]]:
        """Load catalog vectors. Loads with allow_pickle=False (security-safe);
        relies on ids being stored as a fixed-width unicode dtype, never object."""
        import numpy as np

        npz = np.load(path, allow_pickle=False)
        version = (
            npz["_format_version"].item()
            if "_format_version" in npz.files
            else "v1"
        )
        if version != _CACHE_FORMAT_VERSION:
            raise ValueError(
                f"cache format {version!r} != expected {_CACHE_FORMAT_VERSION!r}"
            )
        out: dict[str, dict[str, list[float]]] = {}
        for kind in ("action", "domain", "target"):
            ids = [str(x) for x in npz[f"{kind}_ids"].tolist()]
            vecs = npz[f"{kind}_vecs"].tolist()
            out[kind] = dict(zip(ids, vecs))
        return out

    @staticmethod
    def _save_cache(path: Path, index: dict[str, dict[str, list[float]]]) -> None:
        """Persist catalog vectors so subsequent runs only embed the user's
        query, not the catalog. Ids stored as fixed-width unicode (numpy
        auto-infers width from data) so loading needs no pickle."""
        import numpy as np

        payload: dict[str, Any] = {
            "_format_version": np.asarray(_CACHE_FORMAT_VERSION),
        }
        for kind, items in index.items():
            ids = list(items.keys())
            vecs = np.asarray(list(items.values()), dtype=np.float32)
            # No explicit dtype -> numpy picks '<U{max-len}>' from the data.
            # Catalog ids are short (<=30 chars), so this is fine and avoids
            # object-dtype arrays that would require allow_pickle=True on load.
            payload[f"{kind}_ids"] = np.asarray(ids)
            payload[f"{kind}_vecs"] = vecs
        
        np.savez_compressed(path, _format_version=np.asarray(_CACHE_FORMAT_VERSION), **payload)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _top_k_with_floor(
        self,
        qvec: list[float],
        entries: dict[str, list[float]],
        k: int,
        floor: frozenset[str],
    ) -> list[str]:
        import numpy as np

        ids = list(entries.keys())
        if not ids:
            return sorted(floor & set(self.catalogs.all_domain_ids))  # arbitrary safe set
        mat = np.asarray([entries[i] for i in ids], dtype=np.float32)
        q = np.asarray(qvec, dtype=np.float32)
        # vectors are L2-normalized by sentence-transformers; cosine == dot
        scores = mat @ q
        top_idx = np.argsort(-scores)[:k]
        topk = {ids[i] for i in top_idx}
        # Floor union, but only keep floor ids that actually exist in the catalog
        topk |= {f for f in floor if f in entries}
        return sorted(topk)

    def vectors(self, kind: str) -> dict[str, list[float]]:
        """Public accessor for the cached catalog embeddings.

        `kind` is one of 'action', 'domain', 'target'. Returns the
        {id -> vector} mapping, read-only by convention. Used by the
        relevance pre-computation (intent_risk.relevance) so it can do
        item-vs-item similarity without re-running the embedding model.
        """
        if kind not in self._index:
            raise KeyError(
                f"unknown catalog kind {kind!r}; expected one of "
                f"{tuple(self._index.keys())}"
            )
        return self._index[kind]

    def retrieve(self, query: str) -> tuple[list[str], list[str], list[str]]:
        """Return (action_ids, domain_ids, target_ids) to include in the prompt."""
        qtext = _format_query(query, self.model_name)
        qvec = call_embed(qtext)
        actions = self._top_k_with_floor(
            qvec, self._index["action"], self.top_k_actions, self._floor_actions
        )
        domains = self._top_k_with_floor(
            qvec, self._index["domain"], self.top_k_domains, self._floor_domains
        )
        targets = self._top_k_with_floor(
            qvec, self._index["target"], self.top_k_targets, self._floor_targets
        )
        logger.info(
            "retrieved: %d actions, %d domains, %d targets (out of %d/%d/%d)",
            len(actions), len(domains), len(targets),
            len(self._index["action"]), len(self._index["domain"]), len(self._index["target"]),
        )
        return actions, domains, targets
