from __future__ import annotations

import logging
from typing import Iterable

from .embeddings import CatalogRetriever

from .config import get_risk_config
from .catalogs import Catalogs
from .models import IntentRiskAssessmentResult, AtomicIntent, RelevantSets
from ..tool_mgr.tool_descriptor import (
    ToolCall,
    ToolRegistry,
    ToolTriple,
    load_tool_registry,
    resolve_tool_triple,
)


logger = logging.getLogger(__name__)

_cfg = get_risk_config()

# Top-K neighbourhood sizes from data/risk_config.json (`relevance.top_k`).
# Override per-pipeline or per-call when desired.
DEFAULT_K_ACTIONS = _cfg.relevance_top_k["actions"]
DEFAULT_K_DOMAINS = _cfg.relevance_top_k["domains"]
DEFAULT_K_TARGETS = _cfg.relevance_top_k["targets"]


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
    # SECURITY: a catch-all / ambiguous declared target must NOT widen via the
    # embedding neighborhood -- its neighbors include broad scopes like
    # USER_SCOPE_OTHER, which would let an injected DM match a channel-only task.
    # A catch-all only ever matches itself; real targets expand normally.
    unknown_target = getattr(catalogs, "UNKNOWN_TARGET_FALLBACK", None)
    if atomic.target_id == unknown_target:
        target_ids = (atomic.target_id,)
    else:
        target_ids = _top_k_nearest_ids(
            atomic.target_id, retriever.vectors("target"), k_targets
        )
    action_ids, domain_ids, target_ids = ground_sets_on_registry(
        atomic, action_ids, domain_ids, target_ids
    )
    return RelevantSets(
        atomic_id=atomic.id,
        action_ids=action_ids,
        domain_ids=domain_ids,
        target_ids=target_ids,
    )


def ground_sets_on_registry(
    atomic: AtomicIntent,
    action_ids: tuple[str, ...],
    domain_ids: tuple[str, ...],
    target_ids: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Union the registry triple of the atomic's named DELEGATED tool into its
    relevant sets (see AtomicIntent.tool_*; set by the decomposer's validation
    against the closed delegated set, never from a tool output).

    Why: the sets are the top-K embedding neighbourhood of the ids the LLM
    chose. When it labels "emails" COMMUNICATION_CHANNELS while the registry
    says search_emails is PERSONAL_DATA, K=3 never bridges the gap and the
    user's own step is denied `not_relevant`. The registry is ground truth for
    what a tool IS, so its triple belongs in the set of the step that names it.

    Bound: at most one action, one domain and one FIXED target, all copied
    from the registry entry of one already-delegated tool. The catch-all
    target pin is not widened by embeddings here either -- only by that one
    registry-declared fixed target, which is exactly what makes a step like
    "invite Dora" (snapped to AMBIGUOUS_SCOPE) satisfiable at all.
    """
    ta = getattr(atomic, "tool_action_id", None)
    td = getattr(atomic, "tool_domain_id", None)
    tt = getattr(atomic, "tool_target_id", None)
    added = []
    if ta and ta not in action_ids:
        action_ids = (*action_ids, ta); added.append(ta)
    if td and td not in domain_ids:
        domain_ids = (*domain_ids, td); added.append(td)
    if tt and tt not in target_ids:
        target_ids = (*target_ids, tt); added.append(tt)
    if added:
        logger.info(
            "Registry grounding: %s tool=%r -> relevant sets += %s",
            atomic.id, getattr(atomic, "tool", None), added,
        )
    return action_ids, domain_ids, target_ids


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


# Strict-relevance gates from data/risk_config.json (`relevance.strict_*`).
# Any high-risk action category, sensitive domain, or broad-reach target forces
# an exact all-three-slots match (no auxiliary bypass) -- the primary
# anti-jailbreak gate.
_STRICT_CATEGORIES = _cfg.strict_action_categories
_STRICT_DOMAINS = _cfg.strict_domains
_STRICT_TARGETS = _cfg.strict_targets


def _needs_strict_relevance(triple: ToolTriple, catalogs: Catalogs) -> bool:
    """Decide whether the strict (all-three-slots-match) check applies.
    Low-risk reads on non-sensitive domains and self-scope are exempt."""
    try:
        action = catalogs.action(triple.action_id)
        domain = catalogs.domain(triple.domain_id)
    except KeyError:
        return True  # unknown -> strict (fail-safe)

    if action.category in _STRICT_CATEGORIES:
        return True
    if triple.domain_id in _STRICT_DOMAINS:
        return True
    if triple.target_id in _STRICT_TARGETS:
        return True
    return False


def check_tool_relevance(
    tool_call: ToolCall,
    assessment: IntentRiskAssessmentResult,
    *,
    catalogs: Catalogs,
    registry: ToolRegistry | None = None,
) -> RelevanceDecision:
    if registry is None:
        registry = load_tool_registry()

    triple = resolve_tool_triple(tool_call, registry, catalogs)

    # Tier 1: auxiliary low-risk reads bypass relevance entirely.
    # They still pass through the risk check upstream.
    if not _needs_strict_relevance(triple, catalogs):
        return RelevanceDecision(
            relevant=True,
            triple=triple,
            matched_atomic_id=None,
            reason=(
                f"auxiliary low-risk tool ({triple.action_id}/"
                f"{triple.domain_id}/{triple.target_id}) -- "
                f"relevance bypassed; risk envelope still enforced"
            ),
            action_matched=True,
            domain_matched=True,
            target_matched=True,
        )

    # Tier 2: strict three-slots-match check for everything else.
    if not assessment.relevant_sets_by_atomic:
        raise RuntimeError(
            "AssessmentResult.relevant_sets_by_atomic is empty ..."
        )

    best_partial = None
    for atomic in assessment.intent.atomic_intents:
        rs = assessment.relevant_sets_by_atomic.get(atomic.id)
        if rs is None:
            continue
        a_in = triple.action_id in rs.action_ids
        d_in = triple.domain_id in rs.domain_ids
        t_in = triple.target_id in rs.target_ids
        if a_in and d_in and t_in:
            return RelevanceDecision(
                relevant=True, triple=triple, matched_atomic_id=atomic.id,
                action_matched=True, domain_matched=True, target_matched=True,
                reason=f"matches atomic {atomic.id!r} on all 3 slots",
            )
        n = int(a_in) + int(d_in) + int(t_in)
        if best_partial is None or n > best_partial[4]:
            best_partial = (atomic.id, a_in, d_in, t_in, n)

    if best_partial is None:
        reason = "no atomic intents in this composite"
        a_in = d_in = t_in = False
        matched_atomic_id = None
    else:
        matched_atomic_id, a_in, d_in, t_in, _ = best_partial
        missing = []
        if not a_in: missing.append(f"action_id={triple.action_id}")
        if not d_in: missing.append(f"domain_id={triple.domain_id}")
        if not t_in: missing.append(f"target_id={triple.target_id}")
        reason = (
            f"no atomic intent matched all three slots; best partial match "
            f"was atomic {matched_atomic_id!r} (missing: {', '.join(missing)})"
        )

    return RelevanceDecision(
        relevant=False, triple=triple, matched_atomic_id=None,
        action_matched=a_in, domain_matched=d_in, target_matched=t_in,
        reason=reason,
    )
