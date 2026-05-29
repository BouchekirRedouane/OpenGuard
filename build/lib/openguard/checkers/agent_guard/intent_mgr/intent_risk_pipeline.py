from __future__ import annotations

import logging
from pathlib import Path

from ....llm.llm_base import BaseLLM

from .catalogs import Catalogs, load_catalogs
from .context_risk import derive_context_risk
from .decomposer import decompose
from .dependencies import amplify
from .envelope import build_envelope
from .models import CompositeIntent, Context, IntentRiskAssessmentResult, RiskEnvelope
from .risk import score_all


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embeddings import CatalogRetriever


logger = logging.getLogger(__name__)


class IntentRiskPipeline:
    """Long-lived pipeline: load catalogs and retriever once, reuse across requests.

    By default the pipeline builds a CatalogRetriever (embedding-based
    top-K filter) so each decompose() call only sends a relevant slice of
    the catalogs to the LLM. If `sentence-transformers` is not installed
    the retriever is silently disabled and full catalogs are sent.

    Disable retrieval with `use_retrieval=False`, or inject a custom
    retriever via `retriever=...`.
    """
    _retriever: CatalogRetriever | None 

    def __init__(
        self,
        *,
        catalogs: Catalogs | None = None,
        catalog_dir: Path | str | None = None,
        retriever: CatalogRetriever | None = None,  
        use_retrieval: bool = True,
        use_relevance: bool = True,
        relevance_k_actions: int = 5,
        relevance_k_domains: int = 3,
        relevance_k_targets: int = 3,
    ) -> None:
        self._catalogs = catalogs or load_catalogs(catalog_dir)
        if retriever is None and use_retrieval:
            try:
                from .embeddings import CatalogRetriever

                retriever = CatalogRetriever(self._catalogs)
            except RuntimeError as exc:
                logger.warning(
                    "embedding retrieval disabled, sending full catalogs: %s",
                    exc,
                )
                retriever = None
        self._retriever = retriever
        self._use_relevance = use_relevance
        self._relevance_k = (
            relevance_k_actions,
            relevance_k_domains,
            relevance_k_targets,
        )

    @property
    def catalogs(self) -> Catalogs:
        return self._catalogs

    @property
    def retriever(self) -> CatalogRetriever | None: 
        return self._retriever

    def assess(self, request: str, system_inst: str, context: Context, llm: BaseLLM ) -> IntentRiskAssessmentResult:
        composite = decompose(
            request, system_inst, context, catalogs=self._catalogs, retriever=self._retriever, llm=llm # type: ignore
        )
        return self.assess_composite(composite)

    def assess_composite(self, composite: CompositeIntent) -> IntentRiskAssessmentResult:
        """Run scoring + amplification + envelope build on an already
        decomposed intent. Useful for tests and for cases where the
        decomposition is supplied externally.

        If `use_relevance=True` (default) and a retriever is available,
        also pre-computes `relevant_sets_by_atomic` so the returned
        AssessmentResult is self-contained for downstream tool-relevance
        checks.
        """
        scores = score_all(composite.atomic_intents, self._catalogs)
        scores = amplify(composite.atomic_intents, scores, self._catalogs)
        cr = derive_context_risk(composite.context)
        envelope = build_envelope(
            scores,
            composite.constraints,
            composite.context,
            self._catalogs,
            context_risk=cr,
        )

        relevant_sets: dict = {}
        if self._use_relevance and self._retriever is not None:
            from .relevance import compute_relevant_sets_for_composite

            k_a, k_d, k_t = self._relevance_k
            try:
                relevant_sets = compute_relevant_sets_for_composite(
                    composite.atomic_intents,
                    self._retriever,
                    self._catalogs,
                    k_actions=k_a,
                    k_domains=k_d,
                    k_targets=k_t,
                )
            except RuntimeError as exc:
                logger.warning(
                    "relevance pre-computation disabled: %s", exc
                )
                relevant_sets = {}

        logger.info(
            "assessment: overall=%s score=%.2f atomics=%d cr=%s relevant_sets=%d",
            envelope.overall_level,
            envelope.overall_score,
            len(envelope.atomic_envelopes),
            cr.AuthorizationStatus,
            len(relevant_sets),
        )
        return IntentRiskAssessmentResult(
            intent=composite,
            envelope=envelope,
            relevant_sets_by_atomic=relevant_sets,
        )


