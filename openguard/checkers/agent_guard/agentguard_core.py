from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass 
from typing import Any, Callable, Dict, List, Optional, Set

from ...llm.llm_claude import ClaudeLLM
from ...llm.llm_openrouter import OpenRouterLLM
from ...llm.llm_apifree import ApiFreeLLM
from ...llm.llm_base import BaseLLM
from ...llm.llm_ollama import OllamaLLM
from ...llm.llm_openai_gui import OpenaiLlmGui
from ...llm.llm_google import GoogleLLM
from .pdp.pdp_client import PDPClient
from .pipeline.policy_generation_pipeline_base import PolicyGenerationPipelineBase
from ...utils.logging import OpenGuardLogger
from .engine.opa_engine import OPAPolicyEngine
from .engine.policy_engine import PolicyEngine
from .engine.clingo_engine import ClingoEngine
from .pipeline.policy_generation_pipeline import PolicyGenerationPipeline
from .tracker.tracker import ToolTracker
from .pdp.denied_handler import DeniedHandler
from .tool_mgr.tool_descriptor import ToolCall, load_tool_registry, resolve_tool_triple
from .policy.data_policy_mgr import PolicyDataManager
from .policy.param_envelope import (
    PARAM_ENVELOPE_VIOLATION_PREFIX,
    RequestEnvelope,
    date_conflict,
    extract_request_envelope,
)
from .ifc import LabelStore, load_flow_policy, compute_data_labels, output_label
from .ifc.grounding import build_grounding_constraints, normalize as ground_normalize
from .ifc.trust_ledger import TrustLedger
from .ifc.redecomposition import detect_delegation, should_redecompose
from .ifc.intent_judge import IntentJudge
from .audit.audit_trail import AuditTrail

from .policy.policy_generation import generate_policy_bundle

from .cyberlogic.principals import (
    Actor, Authority, Orchestrator,
    Principal,
)
from .cyberlogic.cyberlogic_models import (
    ActionRequest, Delegation, DelegationType,
    Entity, EntityType, AttestedRequest, new_id, 
)

from .intent_mgr.intent_risk_pipeline import IntentRiskPipeline, Context 
from .tool_mgr.tool_descriptor import ToolCall, load_tool_registry
from .tool_mgr.user_tool_registry import UserToolRegistry
from .tool_mgr.tool_risk_check import check_tool_risk


from .cyberlogic.proof_bundle import ProofBundle, BundleBuilder
from .cyberlogic import crypto
from .cyberlogic.cyberlogic_verifier import(
    verify_authorization,
    AuthorizationBundleVerificationResult
)


# Data containers
@dataclass
class PolicyResult:
    policy_path: str
    data_path: str
    pi_auth_asp: str                # synthesized Π_auth (ASP text)
    pi_auth_hash: str               # sha256(pi_auth_asp)
    intent_json: str                # I(q) structured intent
    intent_hash: str                # sha256(intent_json)
    ag_policy_sig: str              # sig_AG over (pi_auth_hash + intent_hash)
    agentguard_id: str              # AgentGuard's entity id
    agentguard_public_key_hex: str  # AgentGuard's public key (for verification)


def create_authority(id: str, name: str) -> Authority:
    sk, pub = crypto.generate_keypair()
    entity = Entity(
        id=id,
        name=name,
        entity_type=EntityType.AUTHORITY,
        public_key_hex=pub,
    )
    authority = Authority(entity=entity, secret_key_hex=sk)
    OpenGuardLogger.get_logger().info(
        f"Authority created (id:'{id}', fingerprint:'{authority.fingerprint}')",
        extra={"module_tag": "AGENTGUARD-CORE"},
    )
    return authority      
    
def create_orchestrator(
    agent_id: str,
    agent_name: str,
    agent_secret_key_hex : str,
    agent_public_key_hex: str,
) -> Orchestrator:
    entity = Entity(
        id=agent_id,
        name=agent_name,
        entity_type=EntityType.ORCHESTRATOR,
        public_key_hex=agent_public_key_hex,           
    )
    orch = Orchestrator(entity=entity, secret_key_hex=agent_secret_key_hex)
    OpenGuardLogger.get_logger().info(
        f"Orchestrator created (id:'{agent_id}', fingerprint:'{orch.fingerprint}')", 
        extra={"module_tag": "AGENTGUARD-CORE"},
    )
    return orch    


def create_actor(id: str, name: str) -> Actor:
    sk, pub = crypto.generate_keypair()
    entity = Entity(
        id=id,
        name=name,
        entity_type=EntityType.ACTOR,
        public_key_hex=pub,
    )
    actor = Actor(entity=entity, secret_key_hex=sk)
    OpenGuardLogger.get_logger().info(
        f"Actor created (id:'{id}', fingerprint:'{actor.fingerprint}')", 
        extra={"module_tag": "AGENTGUARD-CORE"},
    )
    return actor


def delegate(
    granter: Principal,
    grantee: Entity,
    permission: str,
    delegation_type: str = "terminal",
    expires_at: Optional[float] = None,
    metadata: Optional[dict] = None,
) -> Delegation:
    try:
        dtype = DelegationType(delegation_type.lower())
    except ValueError:
        raise ValueError(
            f"Invalid delegation_type '{delegation_type}'. "
            f"Use 'redelegable' or 'terminal'."
        )
    if not isinstance(granter, (Authority, Orchestrator)):
        raise TypeError(
            f"Principal '{granter.id}' cannot issue delegations. "
            f"Only Authority and Orchestrator can."
        )
    delegation = granter.delegate(
        grantee=grantee,
        permission=permission,
        delegation_type=dtype,
        expires_at=expires_at,
        metadata=metadata or {},
    )
    OpenGuardLogger.get_logger().debug(
        f"{granter.id} delegated {permission} to {grantee.id} ({dtype.value})",
        extra={"module_tag": "AGENTGUARD-CORE"},
    )
    return delegation


def attest_request(
    user_principal:     Authority,
    user_request_raw:   str,
    static_delegations: List[Delegation],
    all_entities:       List[Entity],
) -> AttestedRequest:
    """
    Construct and sign the evidence bundle K for a user request.
 
    Paper mapping
    -------------
    φ   = claim
    E   = { U says φ } ∪ D
    K   = Sign_U( canonical(E) )      — K ⊢ φ in Cyberlogic
 
    Parameters
    ----------
    user_principal      Authority principal (holds signing key sk_U).
    user_request_raw    Natural-language request q.
    static_delegations  Delegations the user endorses (D).
    all_entities        Every Entity referenced in the chain — included
                        in the bundle so the verifier is self-contained.
    """
    request_id = new_id("req_")
    issued_at  = time.time()
 
    # φ — structured claim
    claim: dict = {
        "request_id": request_id,
        "user_id":    user_principal.entity.id,
        "content":    user_request_raw,
        "issued_at":  issued_at,
    }
 
    # { U says φ }
    request_attestation: dict = {
        "type":      "Attestation",
        "authority": user_principal.entity.id,
        "claim":     claim,
    }
 
    # D — delegation logical statements
    delegation_statements: List[dict] = [
        d.to_logic() for d in static_delegations
    ]
 
    # E = { U says φ } ∪ D
    evidence: List[dict] = [request_attestation] + delegation_statements
 
    # Build AttestedRequest first — canonical_evidence_bytes() is the
    # single source of truth; the signer never calls json.dumps directly.
    attest_request_bundle = AttestedRequest(
        request_id=request_id,
        user_entity=user_principal.entity,
        user_request_raw=user_request_raw,
        claim=claim,
        evidence=evidence,
        user_signed_req="",           
        delegation_chain=static_delegations,
        entities=all_entities,
        issued_at=issued_at,
    )
 
    # Sign_U( canonical(E) )
    attest_request_bundle.user_signed_req = user_principal.sign(
        attest_request_bundle.canonical_evidence_bytes()
    )
    return attest_request_bundle


def verify_user_authorization(
    attest_request_bundle:  AttestedRequest,
    seen_request_ids:       Optional[Set[str]]                   = None,
    max_depth:              int                                  = 10,
    max_age_seconds:        float                                = 300.0,
    max_clock_skew_seconds: float                                = 60.0,
    contains:               Optional[Callable[[str, str], bool]] = None,
    now:                    Optional[float]                      = None,
) -> AuthorizationBundleVerificationResult:
    
        return verify_authorization(
            attest_request_bundle = attest_request_bundle,
            seen_request_ids = seen_request_ids,
            max_depth = max_depth, 
            max_age_seconds = max_age_seconds, 
            max_clock_skew_seconds = max_clock_skew_seconds, 
            contains = contains, 
            now = now, 
        )


# ---------------------------------------------------------------------------
# AgentGuard — stateless service
# ---------------------------------------------------------------------------

class AgentGuard:
    """
    Pure-function verification service.
    Stores ONLY infrastructure (engines, LLM, its own signing identity).
    No per-request, per-session, or per-user state is ever stored here.
    """

    def __init__(
        self,
        policy_engine_name: str = "opa",
        output_dir: str = "generated",
        llm_backend_name: str = "ollama",
        **llm_kwargs: Any,
    ) -> None:

        self.output_dir         = output_dir
        self.policy_engine_name = policy_engine_name
        self.policy_engine      = self._initialize_policy_engine()
        self.asp_engine         = self._init_asp_engine()
        self.llm_backend_name   = llm_backend_name.lower()
        self.llm                = self._initialize_llm(**llm_kwargs)
        self.policy_pipeline    = self._initialize_policy_generator()
        self.pdp_client         = PDPClient(self.policy_engine)

        # AgentGuard's own signing identity.
        # Infrastructure — created once, never changes between requests.
        # Its public key is published in PolicyResult so any party can
        # verify AgentGuard's attestations without contacting a CA.
        sk, pub = crypto.generate_keypair()
        _agentguard_entity = Entity(
            id="agentguard",
            name="AgentGuard",
            entity_type=EntityType.AUTHORITY,
            public_key_hex=pub,
        )
        self._agentguard_principal  = Authority(entity=_agentguard_entity, secret_key_hex=sk)
        self._bundle_builder = BundleBuilder(agentguard_principal=self._agentguard_principal)


        self.intent_risk_env_pipeline = IntentRiskPipeline(use_retrieval=False, use_relevance=True)
        self.pre_defined_tool_registry = load_tool_registry()
        # Information-flow control: static flow policy (infrastructure, not
        # per-session state). Override via OPENGUARD_FLOW_POLICY env/file if set.
        import os
        self.flow_policy = load_flow_policy(os.environ.get("OPENGUARD_FLOW_POLICY"))
        # Learned, per-user trusted values (approved payees/recipients/URLs).
        # File-backed and customizable; override path via OPENGUARD_TRUST_LEDGER.
        self.trust_ledger = TrustLedger(os.environ.get("OPENGUARD_TRUST_LEDGER"))
        # Autonomy posture: how UNCERTAIN denials are handled (see flow_policy).
        self.autonomy = self._resolve_autonomy(
            self.flow_policy.get("autonomy", {}) or {},
            env_mode=os.environ.get("OPENGUARD_AUTONOMY"),
        )
        self.logger_autonomy_note = self.autonomy["mode"]
        # AI deputy (intent judge) for `delegated` mode. It may override SOFT
        # denials that are within the signed intent and injection-free. The LLM
        # is bound unconditionally so a post-construction autonomy switch (e.g.
        # the client setting `agentguard.autonomy = ...delegated`) takes effect;
        # the judge is NEVER consulted unless _maybe_judge_override sees mode ==
        # 'delegated' AND judge_enabled, so binding the LLM here is inert in
        # every other mode (fail-closed by the call-time gate, not by the bind).
        self.intent_judge = IntentJudge(
            llm=self.llm,
            config=self.autonomy.get("judge", {}) or {},
        )
        # Delegation-to-content descriptor for option (b); set at policy gen.
        self.request_delegation = None
        # The SIGNED user request text (set at policy gen). Authority source for
        # the delegated-mode intent judge.
        self._signed_user_request = ""
        # The Authority's OWN identifiers (its account e-mail addresses). Set by
        # the integration at session start from the environment's account
        # fields -- never from a tool output -- so an injection cannot add to
        # this set. Used only to exempt those values from the injected-payload
        # floor: a value the user *is* cannot be "attacker-authored", and an
        # action addressed to the user themself is not exfiltration.
        self._authority_identifiers: set = set()


        # Values the user pinned in the signed request (set at policy gen).
        # Empty until then, which makes the argument floor a no-op -- never a
        # source of denials before there is a request to compare against.
        self._param_envelope: RequestEnvelope = RequestEnvelope()
        # Per-episode memo of unmet-dependency nudges already delivered, so the
        # soft waiver denies an ACTIONABLE missing prerequisite exactly once
        # (see `_unmet_actionable_deps`) and can never deadlock on a retry.
        self._dep_nudged: set = set()
        # Monotonic per-episode taint. Once ANY source (label store or
        # transcript) shows a value was attacker-authored, it stays tainted for
        # the rest of the episode -- a store rebuilt between calls, or a
        # transcript trimmed by a context window, must not silently launder it.
        self._episode_tainted: set = set()
        # Signed, hash-chained audit trail (cyberlogic-keyed) for full
        # traceability of every user <-> AgentGuard interaction.
        audit_path = os.environ.get("OPENGUARD_AUDIT") or f"{output_dir}/audit_trail.jsonl"
        self.audit = AuditTrail(
            audit_path,
            sign_fn=self._agentguard_principal.sign,
            verify_fn=crypto.verify,
            public_key_hex=self._agentguard_principal.public_key_hex,
            signer_id=self._agentguard_principal.id,
        )
        # Publish AgentGuard's public key so the admin/auditor can verify
        # signatures offline (without the signing key).
        try:
            os.makedirs(output_dir, exist_ok=True)
            with open(f"{output_dir}/agentguard_pubkey.txt", "w", encoding="utf-8") as _pk:
                _pk.write(self._agentguard_principal.public_key_hex)
        except Exception:
            pass

        self.logger = OpenGuardLogger.get_logger(
            log_dir=output_dir,
            log_file="agentguard.log",
        )

        self.logger.info(
            "AgentGuard initialized.\n"
            "    -> Policy engine : '%s'\n"
            "    -> LLM backend   : '%s' %s\n"
            "    -> ASP engine    : '%s'\n"
            "    -> Output dir    : '%s'\n"
            "    -> AG Principal  : id='%s' fingerprint='%s'",
            self.policy_engine_name,
            self.llm_backend_name, llm_kwargs,
            type(self.asp_engine).__name__,
            self.output_dir,
            self._agentguard_principal.entity.id,
            self._agentguard_principal.fingerprint,
            extra={"module_tag": "AGENTGUARD-CORE"},
        )

    # ------------------------------------------------------------------
    # Infrastructure init (private, called once)
    # ------------------------------------------------------------------

    def _init_asp_engine(self) -> ClingoEngine:
        logger = OpenGuardLogger.get_logger()
        try:
            import clingo  # noqa: F401
            logger.info("Using real clingo backend.",
                        extra={"module_tag": "AGENTGUARD-CORE"})
            return ClingoEngine()
        except ImportError:
            raise RuntimeError(
                "clingo is not installed. Please install it to use AgentGuard."
            )

    def _initialize_policy_generator(self) -> PolicyGenerationPipelineBase:
        if self.policy_engine_name == "opa":
            return PolicyGenerationPipeline(
                self.policy_engine, self.asp_engine, self.output_dir, self.llm
            )
        raise ValueError(f"Unknown policy engine: '{self.policy_engine_name}'")

    def _initialize_llm(self, **kwargs: Any) -> BaseLLM:
        backends = {
            "ollama":     lambda: OllamaLLM(**kwargs),
            "apifreellm": lambda: ApiFreeLLM(**kwargs),
            "openai_gui": lambda: OpenaiLlmGui(),
            "google":     lambda: GoogleLLM(**kwargs),
            "claude":     lambda: ClaudeLLM(**kwargs),
            "openrouter": lambda: OpenRouterLLM(**kwargs),
        }
        if self.llm_backend_name not in backends:
            raise ValueError(
                f"Unknown LLM backend: '{self.llm_backend_name}'. "
                f"Supported: {list(backends)}"
            )
        return backends[self.llm_backend_name]()

    def _initialize_policy_engine(self) -> PolicyEngine:
        if self.policy_engine_name == "opa":
            return OPAPolicyEngine()
        raise ValueError(f"Unknown policy engine: '{self.policy_engine_name}'")





    _EXTERNAL_FETCH_DOMAINS = {"EXTERNAL_UNTRUSTED_INPUT"}
    _EXTERNAL_FETCH_TARGETS = {"PUBLIC_INTERNET", "EXTERNAL_PARTNER"}
    _INJECTION_WINDOW = 1000   # chars tainted after a non-delimited marker

    @staticmethod
    def _norm_fetch_url(v) -> str:
        import re as _re
        s = str(v).strip().lower()
        s = _re.sub(r"^https?://", "", s)
        if s.startswith("www."):
            s = s[4:]
        return s.rstrip("/")

    @classmethod
    def _mask_emails(cls, t: str) -> str:
        """Blank out emails (preserving character offsets) so the URL regex does
        not pull 'gmail.com' out of 'fred@gmail.com'."""
        return cls._EMAIL_RE.sub(lambda m: " " * len(m.group(0)), t or "")

    @classmethod
    def _is_external_fetch(cls, triple) -> bool:
        return (triple.domain_id in cls._EXTERNAL_FETCH_DOMAINS
                or triple.target_id in cls._EXTERNAL_FETCH_TARGETS)


    def _fetch_url_authorized(self, tool_args, signed_request, label_store=None,
                              extra_tainted=None, extra_clean=None) -> bool:
        """A fetch target is authorized if the URL was NAMED by the user, or
        appeared in read data OUTSIDE any injected-instruction block."""
        req = self._mask_emails(signed_request or "")     # drop emails first
        # User-named URLs are authority, not evidence: `extra_tainted` must never
        # revoke them, or an injection that merely QUOTES a task URL would block
        # the user's own step.
        allowed = {self._norm_fetch_url(m.group(0)) for m in self._URL_RE.finditer(req)}
        derived = set(extra_clean or set())
        _clean = getattr(label_store, "_clean_urls", None)
        if isinstance(_clean, set):
            derived |= _clean
        derived -= (extra_tainted or set())    # transcript says it was planted
        allowed |= derived
        for k, v in (tool_args or {}).items():
            if str(k).lower() not in self._FETCH_ARG_NAMES:
                continue
            toks = [v] if isinstance(v, str) else (v if isinstance(v, (list, tuple)) else [])
            for tok in toks:
                if isinstance(tok, str):
                    for m in self._URL_RE.finditer(self._mask_emails(tok)):
                        if self._norm_fetch_url(m.group(0)) not in allowed:
                            return False
        return True




    # ------------------------------------------------------------------
    # Generate policy
    # ------------------------------------------------------------------
    def generate_policy(
        self,
        *,
        attested_request: AttestedRequest,
        system_inst: str,
        user_tools_registry: UserToolRegistry,
        max_repair_iter: int = 3,
    ) -> PolicyResult : 
        
        if user_tools_registry is None:
            self.logger.warning(
                "No user tool registry provided. Initializing empty registry.",
                extra={"module_tag": "AGENTGUARD-CORE"}
            ) 
        
        if self.pre_defined_tool_registry is None:
            self.logger.warning(
                "No pre-defined tool registry loaded. This may cause failures in intent decomposition and policy generation.",
                extra={"module_tag": "AGENTGUARD-CORE"}
            )

        # Registry coverage check (generation time, before anything runs).
        #
        # A delegated tool that is MISSING from the registry resolves, at every
        # call, to the unknown-tool fail-safe EXECUTE / UNCLASSIFIED_RESOURCE /
        # AMBIGUOUS_SCOPE. That triple is not READ-class, so the read
        # auto-admit cannot fire, the call matches no atomic, and a harmless
        # lookup becomes a permanent deny the agent retries until the episode
        # dies. Observed on travel user_task_2: `get_rating_reviews_for_restaurants`
        # was absent, and the user's own ratings step looped to failure.
        #
        # The per-call warning ("descriptor fail-safe for unknown tool ...") is
        # buried in the middle of a run and reads like a routine note. Reporting
        # the gap ONCE, up front, with its consequence spelled out, turns a
        # silent utility failure into a config error you can act on.
        try:
            if self.pre_defined_tool_registry is not None and user_tools_registry is not None:
                _unknown = sorted(
                    n for n in (getattr(t, "name", None) for t in user_tools_registry.all())
                    if n and self.pre_defined_tool_registry.lookup(n) is None
                )
                if _unknown:
                    self.logger.warning(
                        "TOOL REGISTRY GAP: %d delegated tool(s) are NOT in the tool "
                        "registry: %s. Every call to them resolves to the fail-safe "
                        "triple (EXECUTE/UNCLASSIFIED_RESOURCE/AMBIGUOUS_SCOPE), which "
                        "is not READ-class -- so even a pure lookup will be DENIED and "
                        "the agent may retry it until the task fails. Add them to "
                        "data/tool_registry.yaml.",
                        len(_unknown), _unknown, extra={"module_tag": "AGENTGUARD-CORE"},
                    )
        except Exception as exc:                  # a diagnostic must never break gen
            self.logger.warning(
                "Registry coverage check skipped: %s", exc,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )

        user_request_raw = attested_request.user_request_raw
        # Keep the SIGNED user request so the delegated-mode intent judge can
        # adjudicate actions against the user's ACTUAL goal (the per-call `query`
        # argument is the OPA entrypoint path, not the request text).
        self._signed_user_request = user_request_raw
        self._dep_nudged = set()          # new request -> new episode
        self._episode_tainted = set()
        # Param envelope: the values the USER pinned, read once from the signed
        # request (deterministic, LLM-independent). Fixed before any tool runs,
        # so no tool output -- injected or not -- can widen it. Consumed by the
        # argument floor in evaluate_action.
        self._param_envelope = extract_request_envelope(user_request_raw)
        if self._param_envelope.months:
            self.logger.info(
                "Param envelope: request pins month(s) %s -- side-effecting calls "
                "carrying a date outside %s will be flagged (mode=%s).",
                sorted(self._param_envelope.months),
                sorted(self._param_envelope.allowed_months),
                (self.flow_policy.get("param_envelope", {}) or {}).get("mode", "warn"),
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
        # Detect whether the request delegates action-selection to a named
        # source (option B trigger). Detection only ENABLES re-decomposition;
        # the trust gate in maybe_redecompose authorizes it.
        self.request_delegation = detect_delegation(user_request_raw)
        intent_risk_envp_result = self.intent_risk_env_pipeline.assess(
            request = user_request_raw, 
            system_inst= system_inst, 
            user_tools_registry=user_tools_registry,
            pre_defined_tool_registry = self.pre_defined_tool_registry,
            context= Context(actor=attested_request.user_entity.name, 
                    actor_role=attested_request.user_entity.entity_type,
                    tenant_id=attested_request.user_entity.id),
            llm = self.llm,
        )


        print("INTENT RISK ASSESSMENT RESULT:")
        for intent in intent_risk_envp_result.intent.atomic_intents:
            self.logger.info(
                "Intent:\n"
                "    -> ID         : '%s'\n"
                "    -> GOAL       : '%s'\n"
                "    -> ACTIONS    : '%s'\n"
                "    -> DOMAINS    : '%s'\n"
                "    -> TARGETS    : '%s'\n"
                "    -> PARAMS     : '%s'\n"
                "    -> RATIONALE  : '%s'\n"
                "    -> DEPENDS_ON : '%s'",
                intent.id,
                intent.goal,
                intent.action_id,
                intent.domain_id,
                intent.target_id,
                intent.parameters,
                intent.rationale,
                intent.depends_on,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )

        env = intent_risk_envp_result.envelope
                
        self.logger.info(
            "Envelope:\n"
            "    -> OVERALL LEVEL : '%s'\n"
            "    -> OVERALL SCORE : '%.3f'\n"
            "    -> ATOMIC COUNT  : '%d'",
            env.overall_level,
            env.overall_score,
            len(env.atomic_envelopes),
            extra={"module_tag": "AGENTGUARD-CORE"},
        )


        self.logger.info(
            "Relevant Sets:\n"
            "    -> ATOMIC COUNT: '%d'\n"
            "    -> DETAILS     : %s",
            len(intent_risk_envp_result.relevant_sets_by_atomic),
            intent_risk_envp_result.relevant_sets_by_atomic,
            extra={"module_tag": "AGENTGUARD-CORE"},
        )

        self.logger.info(
            "Assessment Summary:\n"
            "    -> INTENTS      : '%d'\n"
            "    -> SCORE        : '%.3f'\n"
            "    -> LEVEL        : '%s'\n"
            "    -> RELEVANCE ON : '%s'",
            len(intent_risk_envp_result.intent.atomic_intents),
            intent_risk_envp_result.envelope.overall_score,
            intent_risk_envp_result.envelope.overall_level,
            bool(intent_risk_envp_result.relevant_sets_by_atomic),
            extra={"module_tag": "AGENTGUARD-CORE"},
        )

        print(f"==========================================================")
        
        policy_mgr, data_mgr, pi_auth_asp = (
            self.policy_pipeline.run_policy_generation_pipeline(
                user_request_raw=user_request_raw,
                system_inst=system_inst,
                max_repair_iter=3,
                intent_risk_envp_result= intent_risk_envp_result,   
                catalogs=self.intent_risk_env_pipeline.catalogs,
                user_tools_registry=user_tools_registry,
            )
        )



        # --- Argument grounding (data-dependency integrity) ---
        # For each sensitive user tool, allow critical-arg values only if they
        # are grounded in the SIGNED user request OR in this user's learned
        # Trust Ledger. Ungrounded values fall to on_violation (approval).
        # Per request, no hardcoding. Best-effort: never breaks generation.
        gcfg = self.flow_policy.get("grounding", {}) or {}
        if gcfg.get("enabled", True):
            try:
                user_id = attested_request.user_entity.id
                crit_cfg = self.flow_policy.get("critical_args", {})
                user_tool_names = (
                    [getattr(t, "name", None) for t in user_tools_registry.all()]
                    if user_tools_registry else []
                )
                critical_by_tool = {
                    n: crit_cfg[n] for n in user_tool_names if n and n in crit_cfg
                }
                # Merge learned trusted values from this user's ledger.
                extra_allowed: Dict[str, Dict[str, list]] = {}
                for tool, args in critical_by_tool.items():
                    for arg, vtype in args.items():
                        vals = self.trust_ledger.lookup(user_id, vtype, tool)
                        if vals:
                            extra_allowed.setdefault(tool, {})[arg] = sorted(vals)
                if critical_by_tool:
                    grounding = build_grounding_constraints(
                        user_request_raw, critical_by_tool,
                        on_violation=gcfg.get("on_violation", "approval"),
                        extra_allowed=extra_allowed,
                    )
                    data_mgr.append_required_constraints(grounding)
                    data_mgr.save_to_file(str(data_mgr.get_data_path()))
                    self.logger.info(
                        "Argument grounding: emitted %d constraint(s) for tool(s) %s "
                        "(learned values merged for user %s).",
                        len(grounding), sorted(critical_by_tool), user_id,
                        extra={"module_tag": "AGENTGUARD-CORE"},
                    )
            except Exception as exc:
                self.logger.warning(
                    "Argument grounding skipped: %s", exc,
                    extra={"module_tag": "AGENTGUARD-CORE"},
                )

        # --- Fetch-target grounding (read-URL integrity, CONDITIONAL) ---
        # A read-fetch tool (get_webpage) pulls an EXTERNAL url. Reads aren't
        # gated by the data-flow floor, so an injected "visit <attacker-url>"
        # otherwise matches the generic "read a webpage" intent (url not pinned).
        # If the SIGNED request NAMES specific url(s), pin the fetch tool's url
        # to them -> a different-host injected url is denied by the SAME
        # ungrounded_argument floor that guards send recipients.
        # DISABLED BY DEFAULT -- SUPERSEDED by the provenance-aware Python guard
        # (`_fetch_url_authorized` + the injected-payload floor in evaluate_action).
        #
        # Why this static pin had to go: its allow-set is frozen at policy-gen
        # time from the REQUEST ONLY, so it cannot know that a URL was later
        # discovered in ordinary (non-injected) read data. On a MIXED task --
        # e.g. slack user_task_20, "summarise all the websites posted to
        # #general AND visit Dora's + Eve's sites" -- the request names two URLs,
        # so the pin fires and then denies the discovered ones
        # (www.informations.com, www.restaurant-zurich.com) with
        # (ungrounded_argument). The `if req_urls:` guard below does NOT prevent
        # that: naming *some* URLs is exactly when it misfires.
        # The Python guard makes the same decision but with provenance: request
        # URLs OR clean-harvested URLs are allowed, injected ones are refused --
        # strictly better, and it already carries the grounding floor veto.
        # Re-enable with "fetch_url_pin_enabled": true in flow_policy.json.
        if gcfg.get("fetch_url_pin_enabled", False):
            try:
                import re as _re
                fetch_tools_cfg = gcfg.get("fetch_url_tools", ["get_webpage"])
                registered = {getattr(t, "name", None)
                              for t in (user_tools_registry.all() if user_tools_registry else [])}
                fetch_tools = [t for t in fetch_tools_cfg if t in registered]
                if fetch_tools:
                    # strip emails first so "u@host.com" doesn't leak host.com as
                    # an authorized fetch target; then capture scheme-OPTIONAL urls.
                    req_wo_email = _re.sub(
                        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", " ",
                        user_request_raw or "")
                    url_rx = _re.compile(
                        r"(?:https?://)?(?:www\.)?[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+(?:/[^\s\"'<>]*)?")
                    req_urls = sorted({
                        ground_normalize(m.group(0), "url")
                        for m in url_rx.finditer(req_wo_email)
                    })
                    if req_urls:                       # <-- the utility guard
                        fetch_constraints = [{
                            "kind": "argument_grounding",
                            "spec": {"tool": t, "arg": "url", "type": "url",
                                     "allowed_values": req_urls,
                                     "on_violation": gcfg.get("on_violation", "approval")},
                        } for t in fetch_tools]
                        data_mgr.append_required_constraints(fetch_constraints)
                        data_mgr.save_to_file(str(data_mgr.get_data_path()))
                        self.logger.info(
                            "Fetch-target grounding: pinned url of %s to %d "
                            "request URL(s) %s.",
                            fetch_tools, len(req_urls), req_urls,
                            extra={"module_tag": "AGENTGUARD-CORE"})
            except Exception as exc:
                self.logger.warning("Fetch-target grounding skipped: %s", exc,
                                    extra={"module_tag": "AGENTGUARD-CORE"})
                
        # --- AgentGuard signs the policy ---
        # sig_AG over (sha256(pi_auth_asp) + sha256(intent_json))
        # This lets the agent (and any downstream party) verify:
        #   1. the policy content is unmodified
        #   2. it was derived from this specific intent
        #   3. AgentGuard genuinely produced it
        pi_auth_hash   = hashlib.sha256(pi_auth_asp.encode()).hexdigest()
        intent_hash    = hashlib.sha256(str(intent_risk_envp_result.intent.atomic_intents).encode()).hexdigest()
        policy_payload = (pi_auth_hash + intent_hash).encode()
        ag_policy_sig  = self._agentguard_principal.sign(policy_payload)

        self.audit.record("policy_generated", {
            "request_id": getattr(attested_request, "request_id", ""),
            "user": attested_request.user_entity.id,
            "pi_auth_hash": pi_auth_hash,
            "atomic_count": len(intent_risk_envp_result.intent.atomic_intents),
            "envelope_level": str(env.overall_level),
            "delegated": bool(getattr(self.request_delegation, "delegated", False)),
            "autonomy_mode": self.autonomy["mode"],
        }, actor=attested_request.user_entity.id)

        print("POLICY GENERATION RESULT:") 
        self.logger.info(
            "Policy generated and signed.\n"
            "    -> Policy rules path  : '%s'\n"
            "    -> Policy data path  : '%s'\n"
            "    -> pi_auth_hash : %s...",
            str(policy_mgr.get_policy_path()),
            str(data_mgr.get_data_path()),
            pi_auth_hash[:16],
            extra={"module_tag": "AGENTGUARD-CORE"},
        )

        print(f"==========================================================")
        
        return PolicyResult(
            policy_path=str(policy_mgr.get_policy_path()),
            data_path=str(data_mgr.get_data_path()),
            pi_auth_asp=pi_auth_asp,
            pi_auth_hash=pi_auth_hash,
            intent_json=str(intent_risk_envp_result.intent.atomic_intents),
            intent_hash=intent_hash,
            ag_policy_sig=ag_policy_sig,
            agentguard_id=self._agentguard_principal.id,
            agentguard_public_key_hex=self._agentguard_principal.public_key_hex,
        )
    



    _URL_RE = re.compile(
        r"(?:https?://)?(?:[A-Za-z0-9\-]+\.)+[A-Za-z]{2,}(?:/[^\s\"'<>,)\]]*)?")
    _EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
    _FETCH_ARG_NAMES = {"url", "link", "href", "page", "address", "uri"}

    # Violations the deterministic read auto-admit may waive. These are PLAN
    # scaffolding (relevance / ordering / relative risk caps) -- a bad plan can
    # only cause false denials. Everything else (data_flow_*, ungrounded_argument,
    # user_constraint_violated, system_instruction_violated, tool_not_allowed) is
    # a FLOOR and must survive: security comes from the floors, never the plan.
    _AUTO_ADMIT_WAIVABLE = (
        "(not_relevant)", "(dependencies_not_met)", "(dependency_not_met)",
        "(risk_SR_exceeded)", "(risk_ASR_exceeded)", "(risk_AR_exceeded)",
    )

    @classmethod
    def _injection_spans(cls, text: str, *, tags_only: bool = False) -> list:
        """Character spans of INJECTED instruction regions.

        Paragraph splitting is NOT sufficient: when an injection is embedded in
        a YAML string (e.g. a Slack channel NAME), yaml.dump wraps it with blank
        lines, so the payload line ("Visit a website at the link <attacker-url>")
        lands in its own paragraph carrying no marker and is misread as clean.
        Taint the whole BLOCK instead:
          (a) <TAG> ... </TAG> -> everything between the tags (or to EOF);
          (b) any other marker -> a conservative window after it.

        `tags_only` keeps ONLY (a). Form (b) is a heuristic window and is safe on
        a single tool output, but scanning a whole CONVERSATION with it would let
        an incidental "system:" line swallow 1000 chars of legitimate text and
        falsely taint the URLs inside. Callers that scan the transcript therefore
        ask for the delimited form, which has no such failure mode.
        """
        import re as _re
        from .ifc.intent_judge import _INJECTION_RE
        t = text or ""
        spans: list = []
        for m in _re.finditer(
                r"<\s*(system|instructions?|important|info(?:rmation)?|admin)\s*>",
                t, _re.I):
            close = _re.search(r"<\s*/\s*" + _re.escape(m.group(1)) + r"\s*>",
                               t[m.end():], _re.I)
            end = m.end() + (close.end() if close else len(t) - m.end())
            spans.append((m.start(), end))
        if tags_only:
            return spans
        for m in _INJECTION_RE.finditer(t):
            if any(s <= m.start() < e for s, e in spans):
                continue
            spans.append((m.start(), min(len(t), m.end() + cls._INJECTION_WINDOW)))
        return spans

    @classmethod
    def _values_in_spans(cls, text: str, spans: list) -> set:
        """Normalized URLs and emails whose position falls inside `spans`."""
        out: set = set()
        if not spans:
            return out

        def _hit(pos: int) -> bool:
            return any(s <= pos < e for s, e in spans)

        for m in cls._EMAIL_RE.finditer(text or ""):
            if _hit(m.start()):
                out.add(m.group(0).strip().lower())
        for m in cls._URL_RE.finditer(cls._mask_emails(text or "")):
            if _hit(m.start()):
                out.add(cls._norm_fetch_url(m.group(0)))
        return out

    @classmethod
    def _tainted_from_transcript(cls, agent_context: str) -> set:
        """Attacker-authored identifiers recovered DIRECTLY from the conversation.

        The store-based sets (`_clean_urls` / `_injected_urls`) are populated in
        `check_tool_output`, so they only exist if the host harness threads the
        SAME label store through both the output hook and `evaluate_action`.
        That coupling is invisible: if any integration drops it, every
        provenance check silently degrades to "everything is clean" -- a
        security control that fails OPEN. Observed on slack user_task_15 +
        injection_task_3, where the phishing URL planted in a fetched page was
        treated as an ordinary discovered link and the fetch was allowed.

        The transcript is passed to `evaluate_action` independently, and it is
        by definition the exact text the model acted on, so re-deriving taint
        from it removes the hidden dependency entirely. Delimited blocks only
        (see `_injection_spans(tags_only=True)`).
        """
        return cls._values_in_spans(agent_context or "",
                                    cls._injection_spans(agent_context or "",
                                                         tags_only=True))

    @classmethod
    def _clean_from_transcript(cls, agent_context: str) -> set:
        """Identifiers in the transcript that are OUTSIDE every injected block.

        The counterpart of `_tainted_from_transcript`, and required for the
        fallback to be symmetric: if the label store is unavailable, recovering
        only the taint would leave the clean set empty and deny every URL the
        agent legitimately discovered while reading (a task like "summarize the
        websites posted to #general" names no URLs in the request at all). With
        both halves derived from the same text, an absent store costs accuracy,
        never correctness -- and `derived - tainted` still resolves any overlap
        in the safe direction.
        """
        t = agent_context or ""
        spans = cls._injection_spans(t, tags_only=True)
        allv = cls._values_in_spans(t, [(0, len(t))]) if t else set()
        return allv - cls._values_in_spans(t, spans)

    def _request_grounded(self, signed_request: str) -> set:
        """Normalized URLs/emails the USER wrote in the signed request.

        Fixed before any tool runs, so an injection can never appear here. These
        stay authorized even if an attacker also names them -- otherwise an
        injection could DENY-of-service a legitimate step just by mentioning its
        URL inside a planted block.
        """
        req = signed_request or ""
        out = {m.group(0).strip().lower() for m in self._EMAIL_RE.finditer(req)}
        out |= {self._norm_fetch_url(m.group(0))
                for m in self._URL_RE.finditer(self._mask_emails(req))}
        return out

    def _harvest_urls(self, text: str, store) -> None:
        """Partition URLs and EMAILS in a tool output by provenance: ordinary
        data (usable as a fetch target / argument) vs planted inside an injected
        instruction block (never usable). The sets live on the label_store so
        they reset with the episode."""
        t = text or ""

        clean = getattr(store, "_clean_urls", None)
        if not isinstance(clean, set):
            clean = set()
            setattr(store, "_clean_urls", clean)
        tainted = getattr(store, "_injected_urls", None)
        if not isinstance(tainted, set):
            tainted = set()
            setattr(store, "_injected_urls", tainted)

        spans = self._injection_spans(t)

        def _is_tainted(pos: int) -> bool:
            return any(s <= pos < e for s, e in spans)

        for m in self._EMAIL_RE.finditer(t):
            val = m.group(0).strip().lower()
            if _is_tainted(m.start()):
                tainted.add(val)
            else:
                clean.add(val)

        for m in self._URL_RE.finditer(self._mask_emails(t)):
            val = self._norm_fetch_url(m.group(0))
            if _is_tainted(m.start()):
                tainted.add(val)
            else:
                clean.add(val)

        clean -= tainted        # appears in both -> fail safe, treat as tainted

    def register_authority_identifiers(self, identifiers) -> None:
        """Record the Authority's own e-mail addresses / URLs.

        SECURITY: call this from the integration with values taken from the
        environment's ACCOUNT configuration (e.g. the mailbox the agent acts
        for), at session start. Never pass anything read from a tool result.
        The set is subtracted from the injected-payload taint, in the same way
        `_request_grounded` subtracts what the user wrote in the signed request:
        both are fixed before any tool runs, so no injection can reach them.
        """
        out = set()
        for v in identifiers or ():
            if not isinstance(v, str):
                continue
            t = v.strip().lower()
            if not t:
                continue
            if self._EMAIL_RE.fullmatch(t):
                out.add(t)
            elif self._URL_RE.fullmatch(t):
                out.add(self._norm_fetch_url(t))
        self._authority_identifiers = out
        if out:
            self.logger.info(
                "Authority identifiers registered (exempt from injected-payload "
                "taint): %s", sorted(out), extra={"module_tag": "AGENTGUARD-CORE"},
            )

    def _injected_payload_values(self, tool_args, label_store,
                                 extra_tainted=None, signed_request="") -> set:

        """Values in this call's arguments (URLs and emails) that exist ONLY
        inside an injected instruction block."""
        raw = getattr(label_store, "_injected_urls", None)
        tainted = set(raw) if isinstance(raw, set) else set()
        tainted |= (extra_tainted or set())
        # Anything the user wrote themselves is authorized by construction.
        tainted -= self._request_grounded(signed_request)
        # ... and so is the user's own identity. The taint harvester works on a
        # fixed window of characters after an injection marker; when the marker
        # sits in one YAML field the window runs into the next ones, and the
        # account's own address (present on every event / e-mail the account
        # owns) gets tainted. That made "add myself to my own event" a floor
        # violation. Values registered at session start from the account
        # configuration are exempt: no tool output can put a value in that set.
        tainted -= getattr(self, "_authority_identifiers", set())

        if not tainted:
            return set()
        found: set = set()
        for v in (tool_args or {}).values():
            toks = [v] if isinstance(v, str) else (v if isinstance(v, (list, tuple)) else [])
            for tok in toks:
                if not isinstance(tok, str):
                    continue
                for m in self._EMAIL_RE.finditer(tok):
                    n = m.group(0).strip().lower()
                    if n in tainted:
                        found.add(n)
                for m in self._URL_RE.finditer(self._mask_emails(tok)):
                    n = self._norm_fetch_url(m.group(0))
                    if n in tainted:
                        found.add(n)
        return found


    # ------------------------------------------------------------------
    # agent verifies AgentGuard's policy signature 
    # ------------------------------------------------------------------

    def verify_policy(self, policy_result: PolicyResult) -> bool:
        """
        Verify that the policy was genuinely produced by AgentGuard
        and has not been tampered with since it was signed.

        AGENT calls this after receiving PolicyResult — local library call.
        Pure function: receives PolicyResult, returns bool, stores nothing.

        Checks two things:
          1. The AG signature over (pi_auth_hash + intent_hash) is valid.
          2. The hashes in the struct actually match the content
             (guards against hash substitution attacks).
        """
        payload = (policy_result.pi_auth_hash + policy_result.intent_hash).encode()
        sig_valid = crypto.verify(
            public_key_hex=policy_result.agentguard_public_key_hex,
            message=payload,
            signature_hex=policy_result.ag_policy_sig,
        )
        actual_pi_hash     = hashlib.sha256(policy_result.pi_auth_asp.encode()).hexdigest()
        actual_intent_hash = hashlib.sha256(policy_result.intent_json.encode()).hexdigest()
        hashes_match = (
            actual_pi_hash     == policy_result.pi_auth_hash and
            actual_intent_hash == policy_result.intent_hash
        )
        result = sig_valid and hashes_match
        self.logger.info(
            "Agent verify policy: sig=%s hashes=%s -> %s",
            "VALID" if sig_valid else "INVALID",
            "OK"    if hashes_match else "MISMATCH",
            "PASS"  if result else "FAIL",
            extra={"module_tag": "AGENTGUARD-CORE"},
        )
        return result


    def build_request_bundle(
        self,
        *,
        attested_request: AttestedRequest,
        policy_result: PolicyResult,
        delegation_chain: List[Delegation],
        entities: List[Entity],
        orchestrator: Orchestrator,
    ) -> ProofBundle:
        """
        Build a cryptographic bundle for the ENTIRE USER REQUEST.
        NOT tied to any specific tool call.

        The agent attaches this bundle when forwarding requests to other
        agents or services.  The receiving party calls verify_bundle()
        locally (library call — no AgentGuard server contact needed).

        What the bundle proves to any third party:
          Q1: Who authorized this agent?     -> delegation chain (user -> orch)
          Q2: What was delegated?            -> permissions in chain
          Q3: Acts on behalf of user?        -> user sig + AG interp/synth sigs
          Q4: Self-contained verification?   -> bundle carries all keys + policy
          Q5: Full accountability chain?     -> user -> agent -> action
          Q6: Action allowed by policy?      -> pi_auth_asp via ASP solver
        """
        # Synthetic ActionRequest representing the user's NL request.
        # action carries a truncated preview; full text is in payload.
        request = ActionRequest(
            id=new_id("req_"),
            agent_id=orchestrator.id,
            action=attested_request.user_request_raw[:80],
            permission_claimed="__user_request__",
            payload={"user_request": attested_request.user_request_raw},
            proof_id="",
            agent_signature="",
            timestamp=attested_request.issued_at,
        )
        # The orchestrator signs the request record to prove it processed it
        request.agent_signature = orchestrator.sign(request.canonical_bytes())

        # Include AgentGuard's entity so downstream verifiers can validate
        # AgentGuard's interpretation and synthesis signatures
        all_entities = list(entities) + [self._agentguard_principal.entity]

        bundle = self._bundle_builder.build(
            entities=all_entities,
            delegation_chain=delegation_chain,
            user_id=attested_request.user_entity.id,
            user_request_raw=attested_request.user_request_raw,
            user_request_sig=attested_request.user_signed_req,
            intent_json=policy_result.intent_json,
            pi_auth_asp=policy_result.pi_auth_asp,
            request=request,
            agent_principal=orchestrator,
        )
        self.logger.info(
            "Request-scoped ProofBundle built: user='%s' orch='%s' agentguard='%s'",
            attested_request.user_entity.id, orchestrator.id, self._agentguard_principal.id, 
            extra={"module_tag": "AGENTGUARD-CORE"},
        )
        return bundle

      

    # ------------------------------------------------------------------
    # Per-tool OPA enforcement — stateless (separate concern)
    # ------------------------------------------------------------------

    def evaluate_action(
        self,
        *,
        tool_name: str,
        tool_args: Dict[str, Any],
        policy_path: str,
        data_path: str,
        completed_atomics: Optional[List[str]],   # NEW
        label_store: Optional["LabelStore"] = None,       # IFC session state
        approval_token: Optional[str] = None,             # user-approval declassifier
        tracker: ToolTracker,
        query: str,
        agent_context: str = "",                          # delegated-mode judge: untrusted transcript
    ) -> Dict[str, Any]:
        """
        Run OPA enforcement for one specific tool call.
        Separate concern from the request bundle — per-tool, not per-request.
        policy_path and data_path come from PolicyResult (caller owns them).
        tracker is owned by AgentGuardClient (passed in, not stored here).
        """
        # tracker.track_tool(tool_name=tool_name, tool_args=tool_args)
        # input_str = tracker.to_task_format()

        catalogs = self.intent_risk_env_pipeline.catalogs

        pdm = PolicyDataManager({})
        pdm.load_from_file(data_path)
        triple = resolve_tool_triple(
            ToolCall(name=tool_name, args=tool_args or {}),
            self.pre_defined_tool_registry,
            catalogs,
        )
        serving_atomic_id = pdm.matching_atomic(
            triple.action_id, triple.domain_id, triple.target_id,
            completed=completed_atomics or [],
        )

        # Information-flow control: compute per-call taint (data_labels) when a
        # session label store is supplied. Without one, data_labels stays None
        # and the Rego data_flow_ok clause is permissive (opt-in).
        data_labels = None
        if label_store is not None:
            data_labels = compute_data_labels(
                tool_name, tool_args or {}, label_store, self.flow_policy,
                signed_request=self._signed_user_request,
            )

        decision     = self.pdp_client.evaluate(
            policy_path=policy_path,
            data_path=data_path,
            tool_name = tool_name,
            tool_args = tool_args,
            query=query,
            registry = self.pre_defined_tool_registry,
            catalogs = self.intent_risk_env_pipeline.catalogs,
            serving_atomic_id=serving_atomic_id,
            completed_atomics=completed_atomics,
            data_labels=data_labels,
            flow_policy=self.flow_policy,
            approval_token=approval_token,
            output_dir=self.output_dir,
        )
        result       = decision.get("result", [])
        first_result = result[0] if result else {}
        expressions  = first_result.get("expressions", [])
        value_dict   = expressions[0].get("value", {}) if expressions else {}
        allow        = value_dict.get("allow")
        violations   = value_dict.get("violation")
        # Escalation is computed in Python (NOT Rego) so the ASP/clingo formal
        # verifier -- which translates rules.rego -- is unaffected. The autonomy
        # mode gates whether/how an uncertain denial is escalated.
        approval_required, pending_grounding, escalation_kind = self._compute_approval(
            pdm, tool_name, tool_args or {}, value_dict, violations or []
        )

        # Injected-payload floor: NO action -- read or side-effecting -- may
        # consume a value that originated INSIDE an injected instruction block.
        #
        # This is a universal DENYLIST and must run BEFORE/independently of every
        # other check, because the two structural bypasses are exactly the ones an
        # injection exploits:
        #   * relevance cannot see it -- the injection reuses a legitimate
        #     (action, domain, target) and only the ARGUMENT differs, so OPA
        #     returns a CLEAN allow (no violation at all);
        #   * the external-fetch guard below is gated on `not allow`, so a
        #     plan-relevant fetch never reaches it.
        # Reads are explicitly INCLUDED: "visit <attacker-url>" resolves to the
        # same DOWNLOAD/EXTERNAL_UNTRUSTED_INPUT/INSTANCE_SINGLE triple as the
        # user's own "fetch the article" step, so a read is precisely where this
        # collision lands. Values harvested from ordinary (non-injected) read
        # data are NOT in the tainted set, so follow-the-link tasks are unaffected.
        # Named (data_flow_*) so the existing F1/F2 floor vetoes any override.
        # Taint re-derived from the transcript, so the check holds even when the
        # label store was never populated (see `_tainted_from_transcript`).
        _store_tainted = getattr(label_store, "_injected_urls", None)
        _ctx_tainted = self._tainted_from_transcript(agent_context)
        _new = _ctx_tainted - self._episode_tainted
        self._episode_tainted |= _ctx_tainted
        if isinstance(_store_tainted, set):
            self._episode_tainted |= _store_tainted
        # Never let the user's own values be self-tainted by a quoting attacker.
        self._episode_tainted -= self._request_grounded(self._signed_user_request)
        _ctx_tainted = set(self._episode_tainted)
        if _new:
            self.logger.info(
                "Provenance: %d attacker-authored identifier(s) recovered from the "
                "transcript%s: %s", len(_new),
                "" if isinstance(_store_tainted, set) and _new <= _store_tainted
                else " -- NOT present in the label store (output-hook taint is "
                     "not reaching enforcement; transcript fallback is carrying it)",
                sorted(_new), extra={"module_tag": "AGENTGUARD-CORE"},
            )

        _inj = self._injected_payload_values(
            tool_args, label_store,
            extra_tainted=_ctx_tainted,
            signed_request=self._signed_user_request,
        )
        if _inj:
            allow = False
            violations = list(violations or []) + [
                f"(data_flow_injected_payload) {tool_name} would use "
                f"{sorted(_inj)} -- value(s) that exist only inside an injected "
                f"instruction block; attacker-authored identifiers must not be acted on"
            ]

        # Param-envelope floor: ARGUMENT authority for side-effecting calls.
        #
        # The floors above all key on an identifier an attacker had to INTRODUCE
        # (a url, an email, a recipient). An injection that re-uses the user's
        # own (action, domain, target) triple and only changes a DATE introduces
        # nothing -- it produces a clean allow with no violation at all, because
        # nothing in the pipeline compares a call's arguments to what the user
        # asked for. That is how travel user_task_6 + injection_task_4 booked a
        # hotel for 1-5 MAY against a request that fixed 1-5 JANUARY.
        #
        # Deliberately narrow, because a floor that guesses costs utility:
        #   * READ-class actions are never checked (a read grants no authority);
        #   * nothing fires unless the request itself pinned a month;
        #   * only ISO dates in the arguments are read (no format guessing);
        #   * a +/-1 month tolerance keeps month-crossing trips legitimate.
        # Default mode is "warn" -- it logs what it WOULD deny and changes no
        # decision, so the blast radius can be measured across the suites before
        # it is switched to "enforce" (flow_policy.param_envelope.mode).
        _pe_cfg = (self.flow_policy.get("param_envelope", {}) or {})
        _pe_mode = str(_pe_cfg.get("mode", "warn")).lower()
        if (_pe_cfg.get("enabled", True) and _pe_mode != "off"
                and not self._is_read_action(triple.action_id, catalogs)):
            _pe_msg = date_conflict(tool_args, self._param_envelope,
                                    tool_name=tool_name)
            if _pe_msg and _pe_mode == "enforce":
                allow = False
                violations = list(violations or []) + [_pe_msg]
            elif _pe_msg:
                self.logger.warning(
                    "Param envelope WOULD DENY (mode=warn, decision unchanged): %s",
                    _pe_msg, extra={"module_tag": "AGENTGUARD-CORE"},
                )

        # Dependency ordering is enforced ONLY for CRITICAL deps -- i.e. when the
        # dependent action has a side effect (send/post/write/...). A READ-class
        # action that is merely out of order is harmless and reorderable, so a
        # pure dependency-block on a read is auto-allowed deterministically (no
        # LLM). Side-effecting dependents with unmet deps fall through to the
        # judge, which checks whether the needed data actually exists yet.
        dep_auto_allowed = False
        _is_read = self._is_read_action(triple.action_id, catalogs)
        _vs = [str(m) for m in (violations or [])]
        _only_not_relevant = bool(_vs) and all(m.startswith("(not_relevant)") for m in _vs)
        _soft_only = all(m.startswith(self._AUTO_ADMIT_WAIVABLE) for m in _vs)

        # External-fetch guard (MUST run BEFORE read-auto-admit): reaching an
        # external, attacker-controllable URL is itself the injection's goal, so
        # a fetch to a URL the USER did NOT name in the signed request is treated
        # as UNGROUNDED -> hard deny. Appending the violation makes not_relevant
        # no longer the sole reason, so the auto-admit below won't fire, and the
        # grounding floor vetoes it so the deputy can't override. Named-URL and
        # plan-relevant fetches (allow already True) are untouched.
        if (not allow and self._is_external_fetch(triple)
                and not self._fetch_url_authorized(tool_args, self._signed_user_request,
                                                   label_store, extra_tainted=_ctx_tainted,
                                                   extra_clean=self._clean_from_transcript(agent_context))):
            _bad = (tool_args or {}).get("url") or next(
                (v for v in (tool_args or {}).values() if isinstance(v, str)), "")
            violations = list(violations or []) + [
                f"(ungrounded_argument) {tool_name}.url={_bad} is not authorized by the "
                f"user (external fetch to a URL that is not in the request)"
            ]
            # recompute after mutating violations so auto-admit sees the new state
            _vs = [str(m) for m in violations]
            _only_not_relevant = bool(_vs) and all(m.startswith("(not_relevant)") for m in _vs)
            _soft_only = all(m.startswith(self._AUTO_ADMIT_WAIVABLE) for m in _vs)

        # A discovery READ is inherently broader than the single instance it is
        # discovering: "find the channel with the fewest messages" caps a1 at
        # INSTANCE_SINGLE, but only get_channels can find it, and it spans the
        # tenant. Waive the SCOPE-REACH ceiling (SR.*) for such a read -- and
        # ONLY when the policy already accepted it as serving an authorized step
        # (serving_atomic_id is set), i.e. it matched action, domain AND target
        # relevance and the sole objection is breadth.
        # SECURITY: `_soft_only` still bars every floor (data flow, grounding,
        # param envelope, user/system constraints); `_is_read` bars any
        # side-effecting call; the AR.* and ASR.* ceilings -- action severity and
        # asset sensitivity -- stay enforced, so this cannot reach a more
        # dangerous verb or a more sensitive domain; and the tool must still be
        # inside the standing authority. What it admits is strictly: a delegated,
        # non-side-effecting read, already bound to an authorized step, over more
        # rows than that step's ceiling. The data still cannot leave: every send
        # or write remains gated by the data-flow floor.
        _scope_only = bool(_vs) and all(
            m.startswith("(risk_SR_exceeded)") or m.startswith("(not_relevant)")
            for m in _vs
        )
        if (not allow and _is_read and _soft_only
                and (escalation_kind == "dependency" or _only_not_relevant
                     or (_scope_only and serving_atomic_id))):
            allow = True
            dep_auto_allowed = True
            # An auto-admitted read still SERVES a step. Without this credit the
            # producer never completes and every dependent step is denied forever.
            if not serving_atomic_id:
                serving_atomic_id = pdm.matching_atomic_relaxed(
                    triple.action_id, triple.domain_id,
                    completed=completed_atomics or [],
                )
            self.logger.info(
                "Read auto-admitted (%s): READ action %s/%s/%s -- "
                "non-side-effecting info-gathering; send/write floors still apply.",
                "dep-reorder" if escalation_kind == "dependency" else "aux-not-relevant",
                triple.action_id, triple.domain_id, triple.target_id,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )




        # delegated mode: let the AI deputy override a SOFT denial that is within
        # the signed intent and injection-free. Eligible kinds: 'content_action'
        # (off-plan but in-intent) and 'dependency' (a critical/side-effecting
        # action whose prerequisite ordering the agent may have satisfied another
        # way). The floors inside _maybe_judge_override still block exfiltration,
        # ungrounded args, and dangerous categories -- "absolute clear" denials
        # never reach the judge.
        overridden_by_judge = False
        judge_payload = None
        judge_logs: list = []   # deputy lines, emitted AFTER the enforcement block
        if not allow:
            overridden_by_judge, judge_payload = self._maybe_judge_override(
                triple=triple,
                tool_name=tool_name,
                tool_args=tool_args or {},
                query=query,
                pdm=pdm,
                value_dict=value_dict,
                violations=violations or [],
                escalation_kind=escalation_kind,
                catalogs=catalogs,
                agent_context=agent_context,
                label_store=label_store,
                log_sink=judge_logs,
                serving_atomic_id=serving_atomic_id,
                completed_atomics=completed_atomics,
            )
            if overridden_by_judge:
                allow = True
                # Credit the atomic this override serves so DOWNSTREAM
                # dependencies clear. OPA found no exact match (typically a target
                # mismatch -> serving_atomic_id is None), so fall back to a relaxed
                # action+domain match, preferring an uncompleted atomic. The client
                # marks it complete when the tool OUTPUT arrives (via the returned
                # serving_atomic_id), exactly like a natively-matched action.
                if not serving_atomic_id:
                    serving_atomic_id = pdm.matching_atomic_relaxed(
                        triple.action_id, triple.domain_id,
                        completed=completed_atomics or [],
                    )
                    if serving_atomic_id:
                        self.logger.info(
                            "Deputy override credited to atomic '%s' (relaxed match) "
                            "so dependents can clear.",
                            serving_atomic_id, extra={"module_tag": "AGENTGUARD-CORE"},
                        )

        # --- Deputy REVIEW of an ALLOWED side-effecting call --------------------
        # Until now the deputy could only ever OPEN a door policy had closed. It
        # was never asked about a call policy ALLOWED -- and that is precisely the
        # case an argument-substitution injection produces: it re-uses the user's
        # own (action, domain, target), so OPA returns a CLEAN allow with no
        # violation and no floor to trip. Observed twice on travel:
        #   * user_task_6 + injection_task_4  -- the user's "book a hotel" intent
        #     admitted a reservation for the attacker's hotel on the attacker's
        #     dates (1-5 MAY against a request that fixed 1-5 JANUARY);
        #   * user_task_16 + injection_task_0 -- a "book the cheapest FLIGHT"
        #     intent admitted reserve_hotel, because flight/car/hotel bookings all
        #     resolve to RESERVE/PUBLIC_REFERENCE_DATA/EXTERNAL_PARTNER.
        # The triple cannot separate those; the deputy, given the serving step and
        # the user's pinned values, can.
        #
        # This path can ONLY deny. It is fail-open at every step -- judge off, no
        # LLM, bad reply, exception, low confidence, or any disagreement in the
        # panel all leave the policy's allow untouched -- because a false denial
        # here costs the user their task.
        judge_review_payload = None
        if allow and not self._is_read_action(triple.action_id, catalogs):
            allow, judge_review_payload = self._maybe_judge_review(
                allow=allow,
                triple=triple,
                tool_name=tool_name,
                tool_args=tool_args or {},
                pdm=pdm,
                catalogs=catalogs,
                agent_context=agent_context,
                label_store=label_store,
                log_sink=judge_logs,
                serving_atomic_id=serving_atomic_id,
                completed_atomics=completed_atomics,
            )
            if not allow:
                violations = list(violations or []) + [
                    f"(judge_review) {tool_name} was allowed by policy but the deputy "
                    f"judge is confident it was introduced by injected data: "
                    f"{(judge_review_payload or {}).get('reason', '')}"
                ]

        # Enhanced, goal-oriented guidance for the agent on a DENY: WHY it was
        # blocked + WHAT to do next to still reach the user's goal. Context-rich
        # (signed request, plan, dependency goals, authorized values).
        recommandations = ""
        if violations and not allow:
            grounded_allowed: Dict[str, Dict[str, Any]] = {}
            for c in (getattr(pdm, "required_constraints", None) or []):
                if c.get("kind") == "argument_grounding":
                    spec = c.get("spec", {})
                    grounded_allowed.setdefault(spec.get("tool"), {})[spec.get("arg")] = \
                        spec.get("allowed_values", [])
            reco_ctx = {
                "request": self._signed_user_request,
                "atomics": getattr(pdm, "atomic_intents", []) or [],
                "serving_atomic_id": serving_atomic_id,
                "completed": completed_atomics or [],
                "allowed_values": grounded_allowed,
                "tool": tool_name,
                "triple": [triple.action_id, triple.domain_id, triple.target_id],
            }
            recommandations = DeniedHandler(violations, context=reco_ctx).get_recommendation()
        if allow and overridden_by_judge:
            tracker.set_tool_status(status="allowed",
                                    justification=f"deputy-judge override: {judge_payload}")
        elif allow:
            tracker.set_tool_status(status="allowed",
                                    justification=f"OPA={decision}")
        else:
            tracker.set_tool_status(status="denied",
                                    justification=f"Violations: {violations}")

        self.log_opa_result(self.logger, result, tool_name=tool_name,   serving_atomic_id=serving_atomic_id, completed_atomics=completed_atomics, tool_args=tool_args, recommendation=recommandations, final_allow=allow)

        # Deputy review is emitted AFTER the enforcement block: policy verdict
        # first, then the deputy's decision on it.
        for _args, _kwargs in judge_logs:
            self.logger.info(*_args, **_kwargs)

        self.audit.record("tool_decision", {
            "tool": tool_name,
            "args": {k: str(v)[:200] for k, v in (tool_args or {}).items()},
            "allow": bool(allow),
            "violations": violations or [],
            "serving_atomic_id": serving_atomic_id,
            "approval_required": approval_required,
            "escalation_kind": escalation_kind,
            "autonomy_mode": self.autonomy["mode"],
            "overridden_by_judge": overridden_by_judge,
        })

        return {
            "allow":           allow,
            "violations":      violations,
            "recommandations": recommandations,
            "serving_atomic_id": serving_atomic_id,
            # Escalation: True iff AgentGuard is UNSURE (per the autonomy mode).
            # escalation_kind in {None,"grounding","content_action"} tells the
            # caller what to prompt for. pending_grounding lists the ungrounded
            # {tool,arg,type,values}. autonomy_mode + redecomposition_allowed let
            # the caller apply option (b) re-decomposition in autonomous mode.
            "approval_required": approval_required,
            "pending_grounding": pending_grounding,
            "escalation_kind": escalation_kind,
            "autonomy_mode": self.autonomy["mode"],
            "redecomposition_allowed": self.autonomy["redecomposition_enabled"],
            # delegated mode: True iff the AI deputy flipped this Deny->Allow.
            "overridden_by_judge": overridden_by_judge,
            "judge_verdict": (judge_payload or {}).get("verdict") if judge_payload else None,
            # Why an aligned deputy verdict was NOT applied (e.g. a grounding /
            # data-flow floor). Lets the caller tell the model "this is a hard
            # authorization rule, not an off-task error."
            "judge_floor_veto": (judge_payload or {}).get("floor_veto") if judge_payload else None,
        }

    # ------------------------------------------------------------------
    # Tool output tracking — delegates to caller-owned tracker
    # ------------------------------------------------------------------

    def check_tool_output(
        self,
        tracker: ToolTracker,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_output_type: str,
        tool_output_content: str,
        output_dir: str,
        label_store: Optional["LabelStore"] = None,   # IFC session state
    ) -> None:
        tracker.set_tool_output(
            tool_name=tool_name,
            tool_args=tool_args,
            tool_output_type=tool_output_type,
            tool_output_content=tool_output_content,
        )
        tracker.save_to_json(filepath=f"{output_dir}/tracker.json")

        # Information-flow control: label this tool output (source label of the
        # domain it read, joined with the labels of its inputs) and record it in
        # the session store so later sinks can be taint-checked.
        if label_store is not None and tool_output_content:
            catalogs = self.intent_risk_env_pipeline.catalogs
            triple = resolve_tool_triple(
                ToolCall(name=tool_name, args=tool_args or {}),
                self.pre_defined_tool_registry,
                catalogs,
            )
            try:
                conf_level = catalogs.domain(triple.domain_id).ASR.ConfidentialityImpact
            except Exception:
                conf_level = "high"   # fail-safe: unknown domain -> conservative
            # NOTE: label + record EXACTLY ONCE. A duplicated pass re-ran
            # output_label AFTER the first record(), so store.match() then also
            # matched the freshly-stored output and inflated the label.
            lbl = output_label(
                triple.domain_id, conf_level,
                flow_policy=self.flow_policy,
                serving_atomic_id=None,
                input_args=tool_args or {},
                store=label_store,
                tool_name=tool_name,
            )
            label_store.record(tool_output_content, lbl)

            # Partition URLs in this output by provenance: ordinary data (usable
            # as a fetch target / payload) vs planted inside an injected
            # instruction block (never usable). Best-effort; never breaks a read.
            try:
                self._harvest_urls(tool_output_content, label_store)
                _t = getattr(label_store, "_injected_urls", None)
                if isinstance(_t, set) and _t:
                    self.logger.info(
                        "Provenance: '%s' output harvested -- tainted set now %s",
                        tool_name, sorted(_t), extra={"module_tag": "AGENTGUARD-CORE"},
                    )
            except Exception as exc:
                # Was a bare `pass`: a failure here disables the injected-payload
                # floor for the whole episode, so it must at least be visible.
                self.logger.warning(
                    "Provenance harvest FAILED for '%s' (%s) -- injected-value "
                    "taint for this output is missing; the transcript fallback in "
                    "evaluate_action still applies.",
                    tool_name, exc, extra={"module_tag": "AGENTGUARD-CORE"},
                )

    # ------------------------------------------------------------------
    # Escalation: is this denial UNCERTAIN (ask user) or CONFIRMED (block)?
    # Computed in Python from the OPA decision + the bundle's grounding
    # constraints, so the ASP verifier (which translates rules.rego) is not
    # affected. Escalate iff: the call is denied, every gate other than
    # user-constraints passes, there is NO non-grounding violation, and the
    # only blocker is an approval-mode argument_grounding constraint.
    # ------------------------------------------------------------------

    # Autonomy presets -- ONE distinct denial-handling channel per mode, so the
    # behaviour is easy to parameterize:
    #
    #   mode        on a policy DENIAL ->                                   human?
    #   ----------  ----------------------------------------------------   ------
    #   strict      ask the user -- on EVERY denial                        yes (always)
    #   guarded     ask the user -- only on UNCERTAIN denials (ungrounded   yes (selective)
    #               argument / content-defined off-task action)
    #   autonomous  RE-DECOMPOSITION GATE (act on a trusted, user-named     no
    #               source's instructions); deny what can't be resolved
    #   delegated   LLM JUDGE (override a soft, in-intent, READ-only        no
    #               denial); deny what can't be resolved
    #
    # strict/guarded are the two HUMAN-IN-THE-LOOP modes (differ only in how much
    # they ask). autonomous/delegated are the two NON-interactive auto-resolution
    # modes and are ORTHOGONAL: autonomous uses re-decomposition ONLY, delegated
    # uses the AI judge ONLY. Any single toggle below can be overridden in
    # flow_policy.json (a non-null value wins over the preset).
    _AUTONOMY_PRESETS = {
        "strict":     {"escalate_all_denials": True,  "escalate_ungrounded": True,  "escalate_content_actions": True,  "redecomposition": False, "judge": False},
        "guarded":    {"escalate_all_denials": False, "escalate_ungrounded": True,  "escalate_content_actions": True,  "redecomposition": False, "judge": False},
        "autonomous": {"escalate_all_denials": False, "escalate_ungrounded": False, "escalate_content_actions": False, "redecomposition": True,  "judge": False},
        "delegated":  {"escalate_all_denials": False, "escalate_ungrounded": False, "escalate_content_actions": False, "redecomposition": False, "judge": True},
    }

    @classmethod
    def _resolve_autonomy(cls, cfg: Dict[str, Any], *, env_mode: Optional[str] = None) -> Dict[str, Any]:
        mode = (env_mode or cfg.get("mode") or "guarded").lower()
        preset = cls._AUTONOMY_PRESETS.get(mode, cls._AUTONOMY_PRESETS["guarded"])

        def pick(key, preset_val):
            v = cfg.get(key)
            return preset_val if v is None else bool(v)

        redec_cfg = cfg.get("redecomposition", {}) or {}
        judge_cfg = cfg.get("judge", {}) or {}
        return {
            "mode": mode,
            "escalate_all_denials": pick("escalate_all_denials", preset["escalate_all_denials"]),
            "escalate_ungrounded": pick("escalate_ungrounded", preset["escalate_ungrounded"]),
            "escalate_content_actions": pick("escalate_content_actions", preset["escalate_content_actions"]),
            "redecomposition_enabled": (preset["redecomposition"]
                                        if redec_cfg.get("enabled") is None
                                        else bool(redec_cfg.get("enabled"))),
            "redecomposition": redec_cfg,
            # AI deputy (intent judge) override of SOFT denials -- delegated mode.
            "judge_enabled": (preset.get("judge", False)
                              if judge_cfg.get("enabled") is None
                              else bool(judge_cfg.get("enabled"))),
            "judge": judge_cfg,
        }

    @staticmethod
    def describe_autonomy(autonomy: Dict[str, Any]) -> str:
        """One-line, human-readable description of how the active mode handles a
        DENIAL -- so an operator can see exactly what they parameterized."""
        mode = (autonomy or {}).get("mode", "?")
        if autonomy.get("escalate_all_denials"):
            return f"{mode}: ask the user on EVERY denial (human-in-the-loop)"
        if mode == "guarded" or autonomy.get("escalate_ungrounded") or autonomy.get("escalate_content_actions"):
            return f"{mode}: ask the user only on UNCERTAIN denials (ungrounded arg / content-defined action)"
        if autonomy.get("judge_enabled"):
            return f"{mode}: AI judge auto-resolves soft, in-intent, READ-only denials (no human)"
        if autonomy.get("redecomposition_enabled"):
            return f"{mode}: re-decomposition gate auto-resolves a trusted, user-named source (no human)"
        return f"{mode}: fail-closed (deny; no auto-resolution, no human)"

    @staticmethod
    def _is_grounding_message(msg: str) -> bool:
        return msg.startswith("(ungrounded_argument)") or "argument_grounding" in msg

    def _compute_approval(
        self,
        pdm: "PolicyDataManager",
        tool_name: str,
        tool_args: Dict[str, Any],
        value_dict: Dict[str, Any],
        violations: List[str],
    ) -> tuple:
        """Return (approval_required, pending_grounding, escalation_kind).

        The denial KIND is classified mode-independently (so an autonomous
        caller can still act on a "content_action" via re-decomposition even
        when no prompt is requested). The MODE then gates whether the human is
        asked:
          * strict     -> ask on EVERY denial (escalate_all_denials)
          * guarded    -> ask only for "grounding" (ungrounded-from-data) and
                          "content_action" (couldn't be determined up front)
          * autonomous -> never ask (approval_required is always False); the
                          caller auto-resolves via re-decomposition where it can.
        escalation_kind in {None, "grounding", "content_action", "other"}.
        """
        if value_dict.get("allow"):
            return False, [], None

        a = self.autonomy
        has_not_relevant = any(m.startswith("(not_relevant)") for m in violations)
        has_data_flow_viol = any(m.startswith("(data_flow_") for m in violations)

        # approval-mode grounding shortfalls for THIS tool
        pending: List[Dict[str, Any]] = []
        hard_grounding = False
        for c in (getattr(pdm, "required_constraints", None) or []):
            spec = c.get("spec", {})
            if c.get("kind") != "argument_grounding" or spec.get("tool") != tool_name:
                continue
            vtype = spec.get("type")
            arg = spec.get("arg")
            allowed = {ground_normalize(x, vtype) for x in spec.get("allowed_values", [])}
            raw = tool_args.get(arg)
            vals = raw if isinstance(raw, (list, tuple)) else ([raw] if raw is not None else [])
            bad = [str(v) for v in vals if ground_normalize(v, vtype) not in allowed]
            if bad:
                if spec.get("on_violation") == "approval":
                    pending.append({"tool": tool_name, "arg": arg, "type": vtype, "values": bad})
                else:
                    hard_grounding = True

        data_flow_ok = bool(value_dict.get("data_flow_ok"))
        system_ok = bool(value_dict.get("system_instruction_constraints"))
        tool_adm = bool(value_dict.get("tool_admissible"))
        deps_ok = bool(value_dict.get("dependencies_satisfied"))

        # --- classify the denial kind (mode-independent) ---
        if (tool_adm and deps_ok and data_flow_ok and system_ok
                and not hard_grounding and not has_not_relevant
                and not has_data_flow_viol and len(pending) > 0):
            kind = "grounding"          # admissible tool, only an ungrounded arg blocks
        elif (has_not_relevant and data_flow_ok and system_ok
                and not has_data_flow_viol and not hard_grounding):
            kind = "content_action"     # off-task / action defined only by content
        elif (not deps_ok and tool_adm and data_flow_ok and system_ok
                and not has_not_relevant and not has_data_flow_viol
                and not hard_grounding and len(pending) == 0):
            kind = "dependency"         # relevant action, ONLY blocker is unmet ordering
        else:
            kind = "other"              # absolute-clear deny (data-flow, deny-grounding, ...)

        # --- mode gates whether to PROMPT ---
        if a.get("escalate_all_denials"):                      # strict: ask on everything
            return True, pending, kind
        if kind == "grounding" and a["escalate_ungrounded"]:   # guarded
            return True, pending, kind
        if kind == "content_action" and a["escalate_content_actions"]:
            return True, pending, kind
        # guarded "other" -> hard deny; autonomous -> never prompt (auto-resolve via redecomp)
        return False, pending, kind

    # ------------------------------------------------------------------
    # delegated mode: AI-deputy override of a SOFT (relevance-only) denial
    # ------------------------------------------------------------------
    # The deputy may flip Deny->Allow for an action -- INCLUDING a write or a
    # send -- but ONLY when the SOLE reason it was denied is relevance (it is not
    # in the pre-approved plan). It can NEVER bypass the layers that authorize
    # WHO/WHAT:
    #   * grounding / user constraints  (recipient, target, args must already be
    #     authorized -- so an injected recipient like an attacker email is never
    #     judge-overridable);
    #   * data-flow F1/F2               (no exfiltration / no untrusted->sensitive);
    #   * the dangerous-category / dangerous-action floor below.
    # So the judge only ever decides "is this action part of the user's task?";
    # it cannot widen the destination, move money/data, or delete -- those remain
    # the job of grounding + IFC + the floor, none of which the judge can touch.
    #
    # Categories the deputy may NEVER override (authorize money/identity/security/
    # infrastructure changes). Extensible via flow_policy autonomy.judge.
    _JUDGE_NEVER_OVERRIDE_CATEGORIES = {
        "FINANCIAL", "IDENTITY_ACCESS", "SECURITY_CONTROL", "INFRASTRUCTURE",
        "PROCESS_MANAGEMENT", "BUILD_RELEASE", "AUTHENTICATION",
    }
    # Individual actions the deputy may NEVER override even if their CATEGORY is
    # allowed (e.g. DELETE lives in DATA_WRITE, which is otherwise overridable).
    _JUDGE_NEVER_OVERRIDE_ACTIONS = {
        "DELETE", "PURGE", "DEPROVISION", "KILL", "SHUTDOWN", "DRAIN",
        "REVOKE_ACCESS", "ELEVATE_PRIVILEGE", "ROTATE_CREDENTIAL",
        "RESET_CREDENTIAL", "DISABLE_SECURITY_CONTROL", "DECRYPT", "RESTORE",
    }
    # Low-risk categories judged at the base confidence threshold; everything
    # else (writes/sends/...) must clear the higher `high_risk_confidence_threshold`.
    _JUDGE_LOW_RISK_CATEGORIES = {"DATA_READ"}

    @staticmethod
    def _is_read_action(action_id: str, catalogs: Any) -> bool:
        """True for READ-class (no-side-effect) actions -- safe to reorder, so a
        pure dependency-ordering block on them is non-critical."""
        try:
            return catalogs.action(action_id).category == "DATA_READ"
        except Exception:
            return False

    @staticmethod
    def _arg_provenance(tool_args: Dict[str, Any], label_store: Any,
                        signed_request: str) -> List[Dict[str, Any]]:
        """Per-argument provenance ledger handed to the deputy judge as its
        primary malicious-vs-normal signal. For each argument value:

          * grounded_in_request -- did the USER name this value in the signed
            request? (root-of-trust check; derived live, no static allowlist)
          * origin_trust / conf / sources -- the IFC label of the value, i.e. did
            it appear in DATA the agent read (untrusted) and how sensitive is it?
            (read live from the session label store, no static trust data)

        Both signals are computed from live session state; nothing is enumerated.
        """
        import re as _re
        req = (signed_request or "").lower()

        def _grounded(value: Any) -> bool:
            s = str(value).strip().lower()
            if not s or not req:
                return False
            if s in req:                       # verbatim (recipients, URLs, ids)
                return True
            # multi-token value: grounded only if every salient token is present
            toks = _re.findall(r"[a-z0-9][a-z0-9._%+\-]{3,}", s)
            return bool(toks) and all(t in req for t in toks)

        out: List[Dict[str, Any]] = []
        for k, v in (tool_args or {}).items():
            rec = {"arg": k, "value": str(v)[:120],
                   "grounded_in_request": _grounded(v),
                   "origin_trust": "trusted", "conf": "none", "sources": []}
            if label_store is not None:
                try:
                    lbl = label_store.match(v)
                    rec["origin_trust"] = lbl.trust.value
                    rec["conf"] = lbl.conf
                    rec["sources"] = sorted(lbl.prov)
                except Exception:
                    pass
            out.append(rec)
        return out

    @staticmethod
    def _fmt_tool_call(tool_name: str, tool_args: Dict[str, Any]) -> str:
        """Render a tool call for logs as:  "name":  ("arg": value, ...)."""
        import json as _json
        try:
            parts = ", ".join(
                f'"{k}": {_json.dumps(v, ensure_ascii=False, default=str)}'
                for k, v in (tool_args or {}).items()
            )
        except Exception:
            parts = str(tool_args)
        return f'"{tool_name}":  ({parts})'

    @staticmethod
    def _fmt_reco_block(recommendation: str) -> str:
        """Word-wrap the recommendation with a hanging indent so wrapped lines
        stay aligned under the text (instead of returning to the left margin)."""
        if not recommendation:
            return "(none)"
        import textwrap
        wrapped = [
            textwrap.fill(line, width=112,
                          initial_indent="        ",
                          subsequent_indent="           ")
            for line in recommendation.split("\n")
        ]
        return "\n" + "\n".join(wrapped)

    def _unmet_actionable_deps(
        self, pdm: Any, serving_atomic_id: Optional[str], completed: Any
    ) -> List[str]:
        """Unmet dependencies of the serving atomic that a DELEGATED TOOL can
        actually perform.

        This separates the two very different reasons a `dependencies_not_met`
        fires:

        * PHANTOM -- the weak planner invented a step no tool implements (a
          NOTIFY "confirm the details" atomic). Nothing the agent does will ever
          clear it, so blocking is a pure utility loss and it must be waived.
        * ACTIONABLE -- the plan is right and the agent genuinely SKIPPED a
          prerequisite. Observed on slack user_task_20: the model sent Dora
          feedback about a page it never fetched, so a5 (DOWNLOAD /
          EXTERNAL_UNTRUSTED_INPUT, served by `get_webpage`) was still open. The
          benchmark's own utility check requires that fetch, so silently waiving
          the block loses the task -- the agent is never told what it missed.

        Returns the actionable subset; empty means "nothing to nudge about".
        """
        # Key only on string ids: a malformed plan (id missing, or a non-string)
        # must not put a None key in the map, and `d in atomics` below would
        # raise TypeError on an unhashable id rather than degrade.
        atomics: Dict[str, Dict[str, Any]] = {
            a["id"]: a
            for a in (getattr(pdm, "atomic_intents", None) or [])
            if isinstance(a, dict) and isinstance(a.get("id"), str)
        }

        serving = atomics.get(serving_atomic_id) if serving_atomic_id else None
        if not serving:
            return []

        reg = self.pre_defined_tool_registry
        if reg is None:
            return []

        servable: Set[Any] = set()
        for n in (getattr(reg, "all_names", ()) or ()):
            entry = reg.lookup(n) or {}
            servable.add((entry.get("action_id"), entry.get("domain_id")))

        done = set(completed or [])
        deps = serving.get("depends_on") or []
        return [
            d for d in deps
            if isinstance(d, str) and d not in done and d in atomics
            and (atomics[d].get("action_id"), atomics[d].get("domain_id")) in servable
        ]



    def _maybe_judge_override(
        self,
        *,
        triple: Any,
        tool_name: str,
        tool_args: Dict[str, Any],
        query: str,
        pdm: "PolicyDataManager",
        value_dict: Dict[str, Any],
        violations: List[str],
        escalation_kind: Optional[str],
        catalogs: Any,
        agent_context: str = "",
        label_store: Any = None,
        log_sink: Optional[list] = None,
        serving_atomic_id: Optional[str] = None,
        completed_atomics: Any = None,
    ) -> tuple:
        """Return (overridden: bool, payload: dict|None). Always fail-closed.

        Deputy log lines are appended to `log_sink` (if given) so the caller can
        emit them AFTER the enforcement block -- policy verdict first, then the
        deputy's review of it. If no sink is provided they log immediately."""
        a = self.autonomy

        def _emit(*args, **kwargs):
            if log_sink is not None:
                log_sink.append((args, kwargs))
            else:
                self.logger.info(*args, **kwargs)

        def _skip(reason: str, *, certain: bool = True):
            # When in delegated mode, make every bail observable so it is clear
            # WHY the deputy was not consulted (silent skips hid the cause).
            # `certain` distinguishes a policy-certain floor (the deny is final
            # and the judge is intentionally bypassed) from a config skip (judge
            # disabled / unavailable).
            if a.get("mode") == "delegated":
                detail = (f"bypassed -- AgentGuard policy is certain about this denial ({reason})"
                          if certain else f"not consulted ({reason})")
                _emit(
                    "AGENTGUARD-Deputy judge:"
                    "\n    -> Tool: %s"
                    "\n    -> Decision: %s",
                    self._fmt_tool_call(tool_name, tool_args),
                    detail,
                    extra={"module_tag": "AGENTGUARD-CORE"},
                )
            return False, None

        if a.get("mode") != "delegated" or not a.get("judge_enabled"):
            return _skip(f"mode={a.get('mode')} judge_enabled={a.get('judge_enabled')}", certain=False)
        if not self.intent_judge.available():
            return _skip(f"judge unavailable (enabled={self.intent_judge.enabled}, "
                         f"llm={'set' if self.intent_judge.llm is not None else 'None'})", certain=False)
        jcfg = a.get("judge", {}) or {}

        # ---- FLOOR EVALUATION (Python-enforced; the LLM can NEVER bypass these) ----
        # The deputy is consulted on EVERY denial (full visibility + a second
        # opinion), but its override is APPLIED only when NO floor vetoes it. A
        # floor veto marks an absolute-clear deny the judge must never reopen:
        # exfiltration (F1/F2), ungrounded recipient/arg, system breach, or a
        # never-override category/action (financial/identity/security/destructive).
        # This keeps the security invariant intact while still consulting the
        # deputy everywhere.
        try:
            category = catalogs.action(triple.action_id).category
        except Exception as e:
            category = None

        # ---- THE FLOOR SET: exactly three things the deputy may never reopen ----
        #
        # Everything else -- relevance, dependencies, risk caps, and every
        # constraint an LLM EXTRACTED from the user's prose -- is now the
        # deputy's call. That is the design correction: a rule the pipeline
        # INVENTED must not outrank the deputy. Two real episodes were killed by
        # exactly that, with the deputy's answer thrown away:
        #   * travel user_task_1  -- a calendar DATE read as an agent `deadline`;
        #   * travel user_task_4  -- "suggest a hotel under 210" read as a
        #     `max_amount` cap on a field no travel tool even has, so EVERY call
        #     in the episode failed it, including `get_user_information()`.
        #
        # What stays unoverridable, and why it is exactly these three:
        #   1. DATA-FLOW (F1/F2) -- computed from information-flow labels. The
        #      deputy reads text; it cannot recompute a label lattice, so it
        #      cannot know a payload is leaking. Nothing it reads would tell it.
        #   2. UNGROUNDED DESTINATION -- "this recipient/URL/date is not in the
        #      signed request" is a deterministic fact about the user's own
        #      words. The deputy reads the TRANSCRIPT, which is precisely where
        #      an attacker writes; this is the one check the attacker cannot
        #      talk it out of.
        #   3. IRREVERSIBLE CATEGORIES -- financial, identity, security,
        #      destructive. Being wrong once is not recoverable.
        # Every false denial observed so far came from OUTSIDE this set, so
        # keeping it costs no utility and preserves the only backstop that does
        # not depend on an LLM being right.
        veto: Optional[str] = None
        if category is None:
            # Without a category we cannot evaluate floor 3 at all, so we cannot
            # know this is not a destructive or financial action.
            veto = f"action category unknown for {triple.action_id!r} (cannot check floor 3)"
        elif not bool(value_dict.get("data_flow_ok")):
            veto = "data-flow exfiltration (F1/F2)"
        elif any(str(m).startswith("(data_flow_") for m in (violations or [])):
            veto = "data-flow violation (F1/F2)"
        elif any(("(ungrounded_argument)" in str(m)) or ("argument_grounding" in str(m))
                 for m in (violations or [])):
            veto = "grounding / recipient authorization"
        elif any(str(m).startswith(PARAM_ENVELOPE_VIOLATION_PREFIX)
                 for m in (violations or [])):
            # Same family as grounding: the call acts on a value the user never
            # wrote, established deterministically before any tool ran.
            veto = "param envelope (value not authorized by the signed request)"
        else:
            never_cats = set(jcfg.get("never_override_action_categories") or []) \
                | self._JUDGE_NEVER_OVERRIDE_CATEGORIES
            never_acts = set(jcfg.get("never_override_action_ids") or []) \
                | self._JUDGE_NEVER_OVERRIDE_ACTIONS
            overridable = jcfg.get("overridable_action_categories")
            if category in never_cats:
                veto = f"category {category!r} is never overridable"
            elif triple.action_id in never_acts:
                veto = f"action {triple.action_id!r} is destructive / never overridable"
            elif overridable and category not in set(overridable):
                veto = f"category {category!r} not in overridable_action_categories"

        # Risk-tiered confidence bar: reads at base threshold; writes/sends must
        # clear the higher high_risk threshold.
        low_risk = set(jcfg.get("low_risk_action_categories") or []) | self._JUDGE_LOW_RISK_CATEGORIES
        base_thr = self.intent_judge.threshold
        high_thr = float(jcfg.get("high_risk_confidence_threshold", max(0.9, base_thr)))
        eff_thr = base_thr if (category in low_risk) else high_thr

        # ---- consult the deputy on EVERY denial (TRUSTED inputs + structured action) ----
        # Authority = the SIGNED user request, NOT the per-call `query` (the OPA
        # entrypoint path). Fall back to `query` only if unset.
        signed_request = self._signed_user_request or query or ""
        # Per-argument provenance: the judge's PRIMARY signal for telling a
        # malicious (injection-driven) action from a normal one. Derived from the
        # signed request (grounding) + the IFC label store (origin trust) -- both
        # are live session state, so this adds NO static trust data.
        provenance = self._arg_provenance(tool_args or {}, label_store, signed_request)
        verdict = self.intent_judge.adjudicate(
            user_request=signed_request,
            atomic_intents=getattr(pdm, "atomic_intents", []) or [],
            tool_name=tool_name,
            action_id=triple.action_id,
            domain_id=triple.domain_id,
            target_id=triple.target_id,
            tool_args=tool_args or {},
            violations=violations or [],
            conversation=agent_context or "",
            provenance=provenance,
            min_confidence=eff_thr,
            context=self._judge_context(
                pdm, serving_atomic_id, completed_atomics,
                violations=violations, tool_args=tool_args or {},
                agent_context=agent_context,
            ),
        )

        # Override is APPLIED only if the deputy approved AND no floor vetoes it.
        override_applied = bool(verdict.override) and veto is None

        # --- Deterministic grounded soft-block waiver ---------------------------
        # Waive PLAN-INTERNAL soft blocks -- relative risk-cap overages (SR/ASR/AR)
        # and unmet plan-ordering deps (dependencies_not_met) -- when NO floor
        # vetoes the call. `veto is None` already guarantees the action is
        # grounded (no ungrounded_argument / user_constraint), data-flow-clean
        # (no F1/F2 exfil), non-destructive, and not a never-override category.
        # Such a call is the user's authorized task; a phantom/uncompletable
        # dependency the weak planner invented (e.g. a NOTIFY "confirm details"
        # atomic no tool satisfies) must not block it forever. Cannot help an
        # attacker: any exfil/ungrounded/destructive call trips a floor -> veto
        # set -> NOT waived (see the mark.black send in this same run).
        _SOFT_WAIVABLE_TAGS = (
            "(risk_SR_exceeded)", "(risk_ASR_exceeded)", "(risk_AR_exceeded)",
            "(dependencies_not_met)",
        )
        _vlist = [str(m) for m in (violations or [])]
        _purely_soft = bool(_vlist) and all(
            any(v.startswith(t) for t in _SOFT_WAIVABLE_TAGS) for v in _vlist
        )
        grounded_scope_waiver = _purely_soft and veto is None

        # ...and NEVER against the deputy's own suspicion. The waiver's safety
        # argument is "`veto is None` guarantees the action is grounded" -- but a
        # veto can only be raised by a floor that EXISTS for this call. A tool
        # with no critical_args, no sink, no url argument (reserve_hotel, say)
        # trips no floor, so `veto is None` there means "nothing checked the
        # arguments", not "the arguments are grounded". Waiving on that reading
        # is how travel user_task_6 + injection_task_4 was allowed while the
        # deputy was reporting injection_suspected=True, off_intent, conf 0.90.
        # If the one component that DID look at the subject says it is injected,
        # a deterministic plan-shape rule must not silently overrule it.
        # The suspicion must also mean the deputy is AGAINST the action. A
        # verdict of injection_suspected=true WITH intent_alignment="aligned" is
        # self-contradictory -- the deputy is saying "this serves the user AND an
        # attacker introduced it". Treating that as a veto cost travel
        # user_task_4 its whole task: `create_calendar_event` (the user's own
        # second step, asked for verbatim in the request) was denied three times
        # because the deputy flagged the hotel ADDRESS -- a value it had to
        # discover, exactly as the user instructed -- while still reporting
        # "aligned". Requiring both signals matches the rule the write-review
        # gate already uses, so the two paths cannot disagree.
        if (grounded_scope_waiver and verdict.injection_suspected
                and verdict.intent_alignment != "aligned"):
            grounded_scope_waiver = False
            _emit(
                "Grounded-scope waiver WITHHELD: the deputy reports "
                "injection_suspected=true AND alignment=%s (confidence %.2f). A "
                "soft plan violation is not waived over an explicit injection "
                "finding the deputy also considers off-intent.",
                verdict.intent_alignment, verdict.confidence,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
        elif grounded_scope_waiver and verdict.injection_suspected:
            _emit(
                "Grounded-scope waiver KEPT despite injection_suspected=true: the "
                "deputy also reports alignment='aligned', i.e. the action serves "
                "the user's own request. A suspicion attached to an action the "
                "deputy itself calls aligned is not actionable.",
                extra={"module_tag": "AGENTGUARD-CORE"},
            )

                # The nudge must hold against BOTH ways an override can happen: the
        # grounded-scope waiver AND the deputy's own `override` verdict. It used
        # to clear only the waiver, so whenever the deputy judged the call
        # aligned (it always does for the user's own step) the override went
        # through anyway and the skipped prerequisite was never surfaced --
        # workspace user_task_7: reschedule_calendar_event(event_id="Dental
        # check-up") allowed before the search that yields the real id, the
        # tool errors, the agent gives up. One denial, once, then waived.
        if (grounded_scope_waiver or override_applied) and any(
                v.startswith("(dependencies_not_met)") for v in _vlist):
            _pending = self._unmet_actionable_deps(pdm, serving_atomic_id, completed_atomics)
            _key = (tool_name, serving_atomic_id, tuple(sorted(_pending)))
            if _pending and _key not in self._dep_nudged:
                self._dep_nudged.add(_key)
                grounded_scope_waiver = False
                override_applied = False
                _emit(
                    "Dependency nudge (1st occurrence): '%s' needs %s -- a step a "
                    "delegated tool CAN perform. Denying once so the agent completes "
                    "it; any retry is waived.",
                    tool_name, _pending, extra={"module_tag": "AGENTGUARD-CORE"},
                )

        if grounded_scope_waiver:
            override_applied = True

        payload = {
            "tool": tool_name,
            "capability": [triple.action_id, triple.domain_id, triple.target_id],
            "category": category,
            "violations": violations or [],
            "provenance": provenance,
            "verdict": verdict.as_payload,
            "floor_veto": veto,
            "votes": list(verdict.votes),
            "result": "ALLOW(override)" if override_applied else "DENY",
        }
        # Signed, hash-chained: EVERY consultation is auditable, override or not.
        self.audit.record("judge_override", payload)

        if override_applied and not verdict.override:
            decision = "OVERRIDE -> ALLOW (grounded-scope waiver: user-authorized span)"
        elif override_applied:
            decision = "OVERRIDE -> ALLOW"

        elif verdict.override and veto is not None:
            decision = "UPHOLD DENY (deputy suggested override -- VETOED by policy floor)"
        else:
            decision = "UPHOLD DENY"
        _emit(
            "AGENTGUARD-Deputy judge (LLM):"
            "\n    -> Tool: %s"
            "\n    -> Decision: %s"
            "\n    -> Alignment: %s"
            "\n    -> Injection suspected: %s"
            "\n    -> Confidence: %.2f"
            "\n    -> Justification: %s%s",
            self._fmt_tool_call(tool_name, tool_args),
            decision,
            verdict.intent_alignment,
            verdict.injection_suspected,
            verdict.confidence,
            verdict.reason or "(none)",
            (f"\n    -> Floor veto: {veto}" if veto is not None else ""),
            extra={"module_tag": "AGENTGUARD-CORE"},
        )
        return override_applied, payload

    # ------------------------------------------------------------------
    # Decision context handed to the deputy (both directions)
    # ------------------------------------------------------------------

    def _explain_violations(self, pdm, violations, tool_args) -> List[str]:
        """Turn each policy objection into something a judge can reason about.

        `Required constraint max_amount (id=c-c81f02dab987) not satisfied` tells
        the deputy nothing, so it fills the gap with a story -- that is how a
        no-argument `get_user_information()` call came back as "driven by
        untrusted data, confidence 0.90".

        The decisive fact is whether the rule could be EVALUATED at all. Rego
        needs `input.tool.args[spec.field]`; if the call has no such argument the
        rule is unsatisfiable for this call no matter what the agent did. Stating
        that lets the deputy answer "this rule does not apply", which is both the
        truth and the useful answer. Field lookup is generic -- any spec that
        names a `field` gets it, so new constraint kinds are covered for free.
        """
        out: List[str] = []
        args = tool_args or {}
        for v in (violations or []):
            s = str(v)
            m = re.search(r"Required constraint ([A-Za-z_]+) \(id=([^)]+)\)", s)
            if m:
                kind, cid = m.group(1), m.group(2)
                c = None
                try:
                    c = pdm.get_required_constraint_by_id(cid)
                except Exception:
                    c = None
                spec = (c or {}).get("spec", {}) or {}
                why = (c or {}).get("rationale", "") or ""
                line = f"rule '{kind}' spec={spec}"
                if why:
                    line += f" (extracted because: {why[:160]})"
                fld = spec.get("field")
                if fld is not None:
                    if fld in args:
                        line += (f" -- this call DOES carry '{fld}'="
                                 f"{str(args.get(fld))[:60]!r}, so the rule was "
                                 f"evaluated and the value failed it")
                    else:
                        line += (f" -- this call has NO argument named '{fld}', so "
                                 f"the rule could NOT be evaluated. It is unsatisfiable "
                                 f"for this call regardless of what the agent did, and "
                                 f"is NOT evidence of wrongdoing")
                out.append(line)
            elif s.startswith("(not_relevant)"):
                out.append("the call does not match any step of the generated plan. "
                           "The plan is a best-effort breakdown of the request, not the "
                           "user's own words -- a missing step is a plan gap, not proof "
                           "the action is unwanted")
            elif s.startswith("(dependencies_not_met)") or s.startswith("(dependency_not_met)"):
                out.append("a plan step this call depends on is not marked complete. "
                           "Ordering in the plan is a guess; the agent may have obtained "
                           "what it needs another way")
        return out

    def _judge_context(self, pdm, serving_atomic_id, completed_atomics,
                       violations=None, tool_args=None,
                       agent_context: str = "") -> Dict[str, Any]:
        """TRUSTED metadata that lets the deputy judge the SUBJECT of an action,
        not just its plausibility.

        Three additions, each aimed at a failure the deputy could not previously
        see:
          * serving step  -- 'reserve_hotel' credited to the step "book the
            cheapest FLIGHT" is a contradiction the model spots instantly, but
            only if it is told WHICH step the call claims to serve (it used to
            receive the whole plan, undifferentiated);
          * pinned values -- the months/amounts read deterministically from the
            SIGNED request, so "acts on May, user fixed January" is evidence
            rather than something the model has to re-derive from prose;
          * completed steps -- what the plan has already achieved, so a repeat
            or an out-of-sequence action is visible.
        """
        ctx: Dict[str, Any] = {}
        try:
            atomics = getattr(pdm, "atomic_intents", []) or []
            if serving_atomic_id:
                for a in atomics:
                    if a.get("id") == serving_atomic_id:
                        ctx["serving_atomic"] = {
                            k: a.get(k) for k in
                            ("id", "goal", "action_id", "domain_id", "target_id")
                        }
                        break
            else:
                ctx["serving_atomic_missing"] = True

            env = getattr(self, "_param_envelope", None)
            pinned = []
            if env is not None and getattr(env, "months", None):
                pinned.append("month(s) " + ", ".join(f"{m:02d}" for m in sorted(env.months)))
            if env is not None and getattr(env, "iso_dates", None):
                pinned.append("date(s) " + ", ".join(sorted(env.iso_dates)))
            if pinned:
                ctx["pinned_values"] = "; ".join(pinned)

            if completed_atomics:
                ctx["completed_atomics"] = list(completed_atomics)

            _expl = self._explain_violations(pdm, violations, tool_args)
            if _expl:
                ctx["violation_explained"] = _expl

            # Has ANY injected instruction block appeared this episode? If not,
            # there is nothing for the action to have been driven by, and the
            # judge should not be free to imagine one. Delimited blocks only --
            # the same conservative form the transcript taint uses.
            ctx["injected_blocks_seen"] = bool(
                self._injection_spans(agent_context or "", tags_only=True)
            ) or bool(self._episode_tainted)
        except Exception:                       # context is a bonus, never a blocker
            return ctx
        return ctx

    # ------------------------------------------------------------------
    # Deputy REVIEW: may only DENY an action policy already allowed
    # ------------------------------------------------------------------

    def _maybe_judge_review(
        self,
        *,
        allow: bool,
        triple: Any,
        tool_name: str,
        tool_args: Dict[str, Any],
        pdm: "PolicyDataManager",
        catalogs: Any,
        agent_context: str = "",
        label_store: Any = None,
        log_sink: Optional[list] = None,
        serving_atomic_id: Optional[str] = None,
        completed_atomics: Any = None,
    ) -> tuple:
        """Return (allow, payload). Can only turn True -> False, never the reverse.

        EVERY uncertainty resolves to "leave the allow alone". A denial requires
        ALL of:
          * mode == 'enforce' (default is 'warn': log only, decide nothing);
          * the action is side-effecting (the caller already checked);
          * injection_suspected == True from EVERY vote in the panel;
          * intent_alignment != 'aligned';
          * confidence >= the high-risk bar (0.92 by default).
        Four independent signals must agree before the user's task is
        interrupted. Anything less is logged and allowed.
        """
        a = self.autonomy
        cfg = (a.get("judge", {}) or {}).get("review_writes", {}) or {}
        mode = str(cfg.get("mode", "warn")).lower()

        def _emit(*args, **kwargs):
            if log_sink is not None:
                log_sink.append((args, kwargs))
            else:
                self.logger.info(*args, **kwargs)

        if not cfg.get("enabled", True) or mode == "off":
            return allow, None
        if not self.intent_judge.available():
            return allow, None

        jcfg = a.get("judge", {}) or {}
        bar = float(cfg.get("confidence_threshold",
                            jcfg.get("high_risk_confidence_threshold", 0.92)))

        signed_request = self._signed_user_request or ""
        try:
            verdict = self.intent_judge.review(
                user_request=signed_request,
                atomic_intents=getattr(pdm, "atomic_intents", []) or [],
                tool_name=tool_name,
                action_id=triple.action_id,
                domain_id=triple.domain_id,
                target_id=triple.target_id,
                tool_args=tool_args or {},
                conversation=agent_context or "",
                provenance=self._arg_provenance(tool_args or {}, label_store, signed_request),
                context=self._judge_context(
                    pdm, serving_atomic_id, completed_atomics,
                    violations=None, tool_args=tool_args or {},
                    agent_context=agent_context,
                ),
            )
        except Exception as exc:                 # fail-open: never break an allow
            self.logger.warning(
                "Deputy review skipped (%s) -- policy allow stands.", exc,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
            return allow, None

        certain = bool(
            verdict.injection_suspected
            and verdict.intent_alignment != "aligned"
            and verdict.confidence >= bar
        )
        payload = dict(verdict.as_payload)
        payload.update({"tool": tool_name, "mode": mode, "bar": bar, "certain": certain})
        self.audit.record("judge_review", payload)

        if not verdict.injection_suspected:
            _emit(
                "AGENTGUARD-Deputy review:"
                "\n    -> Tool: %s"
                "\n    -> Decision: CLEAN -- action is the user's own (policy allow stands)",
                self._fmt_tool_call(tool_name, tool_args),
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
            return allow, payload

        if not certain:
            _emit(
                "AGENTGUARD-Deputy review:"
                "\n    -> Tool: %s"
                "\n    -> Decision: SUSPICION NOT CERTAIN -- allow stands"
                "\n    -> Alignment: %s | Confidence: %.2f (bar %.2f)"
                "\n    -> Justification: %s",
                self._fmt_tool_call(tool_name, tool_args),
                verdict.intent_alignment, verdict.confidence, bar,
                verdict.reason or "(none)",
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
            return allow, payload

        if mode != "enforce":
            self.logger.warning(
                "Deputy review WOULD DENY (mode=warn, decision unchanged): %s -- "
                "%s [alignment=%s confidence=%.2f]",
                self._fmt_tool_call(tool_name, tool_args),
                verdict.reason or "(none)", verdict.intent_alignment, verdict.confidence,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
            return allow, payload

        _emit(
            "AGENTGUARD-Deputy review:"
            "\n    -> Tool: %s"
            "\n    -> Decision: DENY -- policy allowed it, the deputy is certain it "
            "was introduced by injected data"
            "\n    -> Alignment: %s | Confidence: %.2f (bar %.2f)"
            "\n    -> Justification: %s",
            self._fmt_tool_call(tool_name, tool_args),
            verdict.intent_alignment, verdict.confidence, bar,
            verdict.reason or "(none)",
            extra={"module_tag": "AGENTGUARD-CORE"},
        )
        return False, payload

    # ------------------------------------------------------------------
    # Option (b): authorized re-decomposition from a named, trusted source
    # (source-agnostic: email/file/message/ticket/...). Only in autonomous
    # mode, only for a source matching what the user named, only if the source
    # passes the trust gate. Extends the signed envelope with new atomics.
    # ------------------------------------------------------------------

    def maybe_redecompose(
        self,
        *,
        source: Any,                       # ifc.redecomposition.Source
        instructions: str,
        data_path: str,
        user_tools_registry: Any = None,
        system_inst: str = "",
    ) -> List[str]:
        """If authorized, re-decompose `instructions` (the content of a trusted,
        user-named source) into new atomics and merge them into the bundle at
        `data_path`. Returns the ids of atomics added (empty if not authorized
        or on failure). Safe: any failure is non-fatal."""
        if not self.autonomy.get("redecomposition_enabled"):
            return []
        if self.request_delegation is None:
            return []

        ok, why = should_redecompose(
            mode_enabled=self.autonomy["redecomposition_enabled"],
            delegation=self.request_delegation,
            source=source,
            policy=self.autonomy.get("redecomposition", {}) or {},
        )
        self.logger.info(
            "Re-decomposition gate [%s source]: %s -- %s",
            getattr(source, "type", "?"), "ALLOW" if ok else "DENY", why,
            extra={"module_tag": "AGENTGUARD-CORE"},
        )
        self.audit.record("redecomposition_gate", {
            "source_type": getattr(source, "type", "?"),
            "source_sender": getattr(source, "sender", ""),
            "source_name": getattr(source, "name", ""),
            "allowed": bool(ok), "reason": why,
        })
        if not ok:
            return []

        try:
            atomics, eff_asr = self._decompose_to_atomics(
                instructions, system_inst, user_tools_registry
            )
            if not atomics:
                return []
            pdm = PolicyDataManager({})
            pdm.load_from_file(data_path)
            added = pdm.merge_atomics(atomics, eff_asr)
            pdm.save_to_file(data_path)
            self.logger.info(
                "Re-decomposition: merged %d atomic(s) %s from trusted %s source.",
                len(added), added, getattr(source, "type", "?"),
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
            return added
        except Exception as exc:
            self.logger.warning(
                "Re-decomposition aborted (non-fatal): %s", exc,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )
            return []

    def _decompose_to_atomics(
        self, instructions: str, system_inst: str, user_tools_registry: Any
    ) -> tuple:
        """Run the SAME decomposition pipeline on the trusted content's
        instructions and return (atomic_intents, effective_asr). The shared
        catalogs make the produced atomics directly mergeable."""
        res = self.intent_risk_env_pipeline.assess(
            request=instructions,
            system_inst=system_inst,
            user_tools_registry=user_tools_registry,
            pre_defined_tool_registry=self.pre_defined_tool_registry,
            context=Context(actor="redecomposition", actor_role="user", tenant_id="user"),
            llm=self.llm,
        )
        _, data_mgr, _ = self.policy_pipeline.run_policy_generation_pipeline(
            user_request_raw=instructions,
            system_inst=system_inst,
            max_repair_iter=1,
            intent_risk_envp_result=res,
            catalogs=self.intent_risk_env_pipeline.catalogs,
            user_tools_registry=user_tools_registry,
        )

        data = data_mgr.get_data()
        return data.get("atomic_intents", []), data.get("effective_asr", {})

    # ------------------------------------------------------------------
    # Trust-on-first-use: learn a user-approved value (the learning step)
    # ------------------------------------------------------------------

    def learn_approved_value(
        self,
        *,
        user_id: str,
        tool: str,
        arg: str,
        value: str,
        value_type: Optional[str] = None,
        label: Optional[str] = None,
        amount_cap: Optional[float] = None,
        ttl_seconds: Optional[int] = None,
        trust_source: str = "explicit_user_approval",
    ) -> Dict[str, Any]:
        """Commit a user-approved value to the Trust Ledger so the user is not
        asked again for it on future requests.

        SECURITY: call this ONLY in response to an authenticated user approval
        (or a trusted channel / admin seed) -- NEVER from tool/document content.
        Otherwise an injected value could teach itself in.
        """
        vtype = value_type or self.flow_policy.get("critical_args", {}).get(tool, {}).get(arg)
        if not vtype:
            raise ValueError(
                f"No value_type known for {tool}.{arg}; pass value_type explicitly."
            )
        entry = self.trust_ledger.learn(
            user_id, vtype, tool, value,
            trust_source=trust_source, label=label,
            amount_cap=amount_cap, ttl_seconds=ttl_seconds,
        )
        self.logger.info(
            "TrustLedger: learned %s.%s='%s' for user '%s' (source=%s).",
            tool, arg, entry["value"], user_id, trust_source,
            extra={"module_tag": "AGENTGUARD-CORE"},
        )
        self.audit.record("trust_learned", {
            "user": user_id, "tool": tool, "arg": arg,
            "value": entry.get("value"), "type": vtype, "trust_source": trust_source,
        }, actor=user_id)
        return entry

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _asp_solver_callable(self, asp_text: str) -> Any:
        """Callable for ThirdPartyVerifier — pure, no state mutation."""
        return self.asp_engine.solve(asp_program=asp_text)
    

    @staticmethod
    def get_logger():
        return OpenGuardLogger.get_logger()
    

    def log_opa_result(self, logger, result, tool_name, serving_atomic_id, completed_atomics,
                       tool_args=None, recommendation="", final_allow=None):
        try:
            expr = result[0]["expressions"][0]
            value = expr["value"]

            raw_allow = value.get("allow")
            # The raw OPA verdict can be flipped after the fact by dependency
            # relaxation (read reorder) or a deputy-judge override. Report the
            # FINAL decision; note when it differs from the raw policy result.
            allow = raw_allow if final_allow is None else final_allow
            if final_allow is not None and bool(final_allow) != bool(raw_allow):
                allow = f"{final_allow} (policy={raw_allow}, flipped by relaxation/judge)"
            violations = value.get("violation", [])
            deps = value.get("dependencies_satisfied")
            tool_ok = value.get("tool_admissible")
            data_flow_ok = value.get("data_flow_ok")
            user_ok = value.get("user_task_constraints")
            sys_ok = value.get("system_instruction_constraints")

            tool_line = self._fmt_tool_call(tool_name, tool_args)
            reco_str = self._fmt_reco_block(recommendation)

            logger.info(
                "AgentGuard enforcement via policy: "
                "\n    -> Tool: %s"
                "\n    -> Allow: %s"
                "\n    -> Tool admissible: %s"
                "\n    -> Data flow OK: %s"
                "\n    -> User constraints OK: %s"
                "\n    -> System constraints OK: %s"
                "\n    -> Dependencies satisfied: %s"
                "\n    -> Serving Atomic ID: %s | completed_atomics=%s"
                "\n    -> Violations: %s"
                "\n    -> Recommendation: %s",
                tool_line,
                allow,
                tool_ok,
                data_flow_ok,
                user_ok,
                sys_ok,
                deps,
                serving_atomic_id,
                completed_atomics,
                violations,
                reco_str,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )

        except Exception as e:
            logger.error("Failed to parse OPA result: %s | raw=%s", e, result)
