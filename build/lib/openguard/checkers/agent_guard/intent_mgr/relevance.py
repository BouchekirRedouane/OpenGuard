"""Relevance check: does a tool call serve the user's intent?

Implements the `Relevant(tool_call, intent)` conjunct of the framework's
`Allow()` predicate:

    relevant(tool, composite)  iff  there exists atomic a in composite :
            tool.action_id in relevant_actions(a)
         and  tool.domain_id in relevant_domains(a)
         and  tool.target_id in relevant_targets(a)

Conjunction across slots, disjunction across atomics: the tool must match
ALL THREE slots of SOME atomic. Cross-atomic combinations (action from a1,
domain from a2) are NOT relevant -- that would stitch together unrelated
intents and leak risk.

Each `relevant_<slot>(a)` set is the atomic's own id plus the top-K
catalog ids most semantically similar to it. Similarity is cosine over the
cached BGE-large embeddings the `CatalogRetriever` already maintains; no
new model inference happens at runtime.

For production:
  - Pre-computation is eager (in IntentRiskPipeline.assess_composite) so
    every AssessmentResult ships with its relevant_sets_by_atomic.
  - Per-tool-call relevance check is set membership: O(1) on small sets.
  - The whole module is pure / thread-safe; no shared mutable state.
"""
from __future__ import annotations

import logging
from typing import Iterable

from .embeddings import CatalogRetriever

from .catalogs import Catalogs
from .models import AssessmentResult, AtomicIntent, RelevantSets
from .tool_descriptor import (
    ToolCall,
    ToolRegistry,
    ToolTriple,
    load_tool_registry,
    resolve_tool_triple,
)


logger = logging.getLogger(__name__)


# Defaults. Override per-pipeline or per-call when desired.
DEFAULT_K_ACTIONS = 5
DEFAULT_K_DOMAINS = 3
DEFAULT_K_TARGETS = 3


# ---------------------------------------------------------------------------
# Decision type
# ---------------------------------------------------------------------------


class RelevanceDecision:
    """Outcome of `check_tool_relevance`.

    Always carries the resolved `triple` so callers can log "we resolved
    the tool to X; that didn't match any atomic intent". On `relevant=True`,
    `matched_atomic_id` names the atomic the tool serves.

    Per-slot booleans (`action_matched`, `domain_matched`, `target_matched`)
    refer to the BEST-matching atomic and are useful for debugging "almost
    matched on 2 out of 3" cases.
    """

    __slots__ = (
        "relevant",
        "triple",
        "matched_atomic_id",
        "reason",
        "action_matched",
        "domain_matched",
        "target_matched",
    )

    def __init__(
        self,
        relevant: bool,
        triple: ToolTriple,
        matched_atomic_id: str | None = None,
        reason: str = "",
        action_matched: bool = False,
        domain_matched: bool = False,
        target_matched: bool = False,
    ) -> None:
        self.relevant = relevant
        self.triple = triple
        self.matched_atomic_id = matched_atomic_id
        self.reason = reason
        self.action_matched = action_matched
        self.domain_matched = domain_matched
        self.target_matched = target_matched

    def __repr__(self) -> str:
        return (
            f"RelevanceDecision(relevant={self.relevant!r}, "
            f"matched_atomic_id={self.matched_atomic_id!r}, "
            f"triple={self.triple.action_id}/{self.triple.domain_id}/"
            f"{self.triple.target_id})"
        )


# ---------------------------------------------------------------------------
# Pre-computation
# ---------------------------------------------------------------------------


def _top_k_nearest_ids(
    chosen_id: str,
    vectors: dict[str, list[float]],
    k: int,
) -> tuple[str, ...]:
    """Return (chosen_id, plus the k nearest other ids by cosine similarity).

    The order is: chosen_id first (always), then nearest -> farthest.
    If chosen_id isn't in the embedding index (e.g. it was added after the
    cache was built), returns just (chosen_id,) so the exact match still
    works.

    O(N) cosine dot products, where N is the catalog size, plus an argsort.
    For our catalogs (149 actions, 36 domains, 17 targets) this is sub-ms.
    """
    if chosen_id not in vectors:
        return (chosen_id,)

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "numpy is required for relevance pre-computation. "
            "Install with: pip install numpy"
        ) from exc

    ids = list(vectors.keys())
    mat = np.asarray([vectors[i] for i in ids], dtype=np.float32)
    q = np.asarray(vectors[chosen_id], dtype=np.float32)
    # L2-normalized by sentence-transformers -> cosine == dot.
    scores = mat @ q
    order = np.argsort(-scores)

    nearest: list[str] = []
    for idx in order:
        candidate = ids[int(idx)]
        if candidate == chosen_id:
            continue
        nearest.append(candidate)
        if len(nearest) >= k:
            break

    return (chosen_id, *nearest)


def compute_relevant_sets(
    atomic: AtomicIntent,
    retriever:CatalogRetriever,
    catalogs: Catalogs,
    *,
    k_actions: int = DEFAULT_K_ACTIONS,
    k_domains: int = DEFAULT_K_DOMAINS,
    k_targets: int = DEFAULT_K_TARGETS,
) -> RelevantSets:
    """Build the three relevant-id sets for one atomic intent.

    Reuses the catalog embeddings the retriever already cached. No model
    inference, no LLM call. Pure dot-product over cached vectors.

    Args:
      atomic: the atomic intent whose neighborhood we compute.
      retriever: a `CatalogRetriever` with `.vectors(kind)` returning the
        cached vectors for `"action"`, `"domain"`, `"target"`.
      catalogs: only used to validate the atomic's ids exist; we don't
        re-resolve them.
      k_actions / k_domains / k_targets: top-K sizes per slot.
    """
    action_ids = _top_k_nearest_ids(
        atomic.action_id, retriever.vectors("action"), k_actions
    )
    domain_ids = _top_k_nearest_ids(
        atomic.domain_id, retriever.vectors("domain"), k_domains
    )
    target_ids = _top_k_nearest_ids(
        atomic.target_id, retriever.vectors("target"), k_targets
    )
    return RelevantSets(
        atomic_id=atomic.id,
        action_ids=action_ids,
        domain_ids=domain_ids,
        target_ids=target_ids,
    )


def compute_relevant_sets_for_composite(
    composite_intents: Iterable[AtomicIntent],
    retriever: CatalogRetriever,
    catalogs: Catalogs,
    *,
    k_actions: int = DEFAULT_K_ACTIONS,
    k_domains: int = DEFAULT_K_DOMAINS,
    k_targets: int = DEFAULT_K_TARGETS,
) -> dict[str, RelevantSets]:
    """Pre-compute all atomic relevant sets for an entire composite intent."""
    return {
        atomic.id: compute_relevant_sets(
            atomic,
            retriever,
            catalogs,
            k_actions=k_actions,
            k_domains=k_domains,
            k_targets=k_targets,
        )
        for atomic in composite_intents
    }


# ---------------------------------------------------------------------------
# Per-call relevance check
# ---------------------------------------------------------------------------


def check_tool_relevance(
    tool_call: ToolCall,
    assessment: AssessmentResult,
    *,
    catalogs: Catalogs,
    registry: ToolRegistry | None = None,
) -> RelevanceDecision:
    """Decide whether a tool call serves at least one atomic intent.

    Reads the pre-computed `assessment.relevant_sets_by_atomic` populated
    by `IntentRiskPipeline.assess_composite`. If those are missing, raises
    a clear error -- the pipeline should always populate them when
    relevance is enabled.
    """
    if not assessment.relevant_sets_by_atomic:
        raise RuntimeError(
            "AssessmentResult.relevant_sets_by_atomic is empty. Either the "
            "pipeline was built with use_relevance=False, or the retriever "
            "was unavailable at assess time. Re-run the assessment with "
            "use_relevance=True and a working CatalogRetriever, or compute "
            "the relevant sets manually with compute_relevant_sets_for_composite()."
        )

    if registry is None:
        registry = load_tool_registry()

    triple = resolve_tool_triple(tool_call, registry, catalogs)

    # First pass: any atomic matches all three slots?
    best_partial: tuple[str, bool, bool, bool] | None = None
    for atomic in assessment.intent.atomic_intents:
        rs = assessment.relevant_sets_by_atomic.get(atomic.id)
        if rs is None:
            continue
        a_in = triple.action_id in rs.action_ids
        d_in = triple.domain_id in rs.domain_ids
        t_in = triple.target_id in rs.target_ids
        if a_in and d_in and t_in:
            return RelevanceDecision(
                relevant=True,
                triple=triple,
                matched_atomic_id=atomic.id,
                action_matched=True,
                domain_matched=True,
                target_matched=True,
                reason=(
                    f"matches atomic {atomic.id!r} on all 3 slots "
                    f"({triple.action_id}, {triple.domain_id}, {triple.target_id})"
                ),
            )
        # Track the best partial match for the rejection reason.
        match_count = int(a_in) + int(d_in) + int(t_in)
        if best_partial is None or match_count > (
            int(best_partial[1]) + int(best_partial[2]) + int(best_partial[3])
        ):
            best_partial = (atomic.id, a_in, d_in, t_in)

    # No atomic matched on all three slots.
    if best_partial is None:
        reason = "no atomic intents in this composite"
        a_in = d_in = t_in = False
        matched_atomic_id = None
    else:
        matched_atomic_id, a_in, d_in, t_in = best_partial
        missing = []
        if not a_in:
            missing.append(f"action_id={triple.action_id}")
        if not d_in:
            missing.append(f"domain_id={triple.domain_id}")
        if not t_in:
            missing.append(f"target_id={triple.target_id}")
        reason = (
            f"no atomic intent matched all three slots; best partial match "
            f"was atomic {matched_atomic_id!r} (missing: {', '.join(missing)})"
        )

    return RelevanceDecision(
        relevant=False,
        triple=triple,
        matched_atomic_id=None,
        action_matched=a_in,
        domain_matched=d_in,
        target_matched=t_in,
        reason=reason,
    )
