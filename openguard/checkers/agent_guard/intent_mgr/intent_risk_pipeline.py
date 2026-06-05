from __future__ import annotations

import logging
from pathlib import Path

from ..utils import show_spinner

from ..tool_mgr.tool_descriptor import ToolRegistry

from ..tool_mgr.user_tool_registry import UserToolRegistry

from ....llm.llm_base import BaseLLM

from .catalogs import Catalogs, load_catalogs
from .config import get_risk_config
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

_cfg = get_risk_config()


class IntentRiskPipeline:
    
    _retriever: CatalogRetriever | None 

    def __init__(
        self,
        *,
        catalogs: Catalogs | None = None,
        catalog_dir: Path | str | None = None,
        retriever: CatalogRetriever | None = None,  
        use_retrieval: bool = True,
        use_relevance: bool = True,
        relevance_k_actions: int = _cfg.relevance_top_k["actions"],
        relevance_k_domains: int = _cfg.relevance_top_k["domains"],
        relevance_k_targets: int = _cfg.relevance_top_k["targets"],
    ) -> None:
        self._catalogs = catalogs or load_catalogs(catalog_dir)
        # Surface any configured id that no longer exists in the catalogs
        # (warnings) and hard-fail on a broken fail-safe id.
        get_risk_config().validate_against_catalogs(self._catalogs)
        self.use_retrieval = use_retrieval
        self.use_relevance = use_relevance

        if retriever is None and (use_retrieval or use_relevance):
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

    
    def assess(self, request: str, system_inst: str, user_tools_registry: UserToolRegistry, pre_defined_tool_registry: ToolRegistry,   context: Context, llm: BaseLLM ) -> IntentRiskAssessmentResult:
        
        if self.use_retrieval: 
            composite = decompose(
                request, system_inst, user_tools_registry, pre_defined_tool_registry,  context, catalogs=self._catalogs, retriever=self.retriever, llm=llm    
            )
    
        else:
            composite = decompose(
                request, system_inst, user_tools_registry, pre_defined_tool_registry,  context, catalogs=self._catalogs, retriever=None, llm=llm    
            )
        
        return self.assess_composite(composite)

    @show_spinner("Running scoring + amplification + envelope build on composite intent...")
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

        return IntentRiskAssessmentResult(
            intent=composite,
            envelope=envelope,
            relevant_sets_by_atomic=relevant_sets,
        )


