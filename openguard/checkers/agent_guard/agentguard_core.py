from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass 
from typing import Any, Callable, Dict, List, Optional, Set

from ...llm.llm_claude import ClaudeLLM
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
from .ifc import LabelStore, load_flow_policy, compute_data_labels, output_label
from .ifc.grounding import build_grounding_constraints, normalize as ground_normalize
from .ifc.trust_ledger import TrustLedger
from .ifc.redecomposition import detect_delegation, should_redecompose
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
        # Delegation-to-content descriptor for option (b); set at policy gen.
        self.request_delegation = None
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

        user_request_raw = attested_request.user_request_raw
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
                tool_name, tool_args or {}, label_store, self.flow_policy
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

        recommandations = (
            DeniedHandler(violations=violations).get_recommendation()
            if violations else ""
        )
        if allow:
            tracker.set_tool_status(status="allowed",
                                    justification=f"OPA={decision}")
        else:
            tracker.set_tool_status(status="denied",
                                    justification=f"Violations: {violations}")

        self.log_opa_result(self.logger, result, tool_name=tool_name,   serving_atomic_id=serving_atomic_id, completed_atomics=completed_atomics)

        self.audit.record("tool_decision", {
            "tool": tool_name,
            "args": {k: str(v)[:200] for k, v in (tool_args or {}).items()},
            "allow": bool(allow),
            "violations": violations or [],
            "serving_atomic_id": serving_atomic_id,
            "approval_required": approval_required,
            "escalation_kind": escalation_kind,
            "autonomy_mode": self.autonomy["mode"],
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
            lbl = output_label(
                triple.domain_id, conf_level,
                flow_policy=self.flow_policy,
                serving_atomic_id=None,
                input_args=tool_args or {},
                store=label_store,
            )
            label_store.record(tool_output_content, lbl)

    # ------------------------------------------------------------------
    # Escalation: is this denial UNCERTAIN (ask user) or CONFIRMED (block)?
    # Computed in Python from the OPA decision + the bundle's grounding
    # constraints, so the ASP verifier (which translates rules.rego) is not
    # affected. Escalate iff: the call is denied, every gate other than
    # user-constraints passes, there is NO non-grounding violation, and the
    # only blocker is an approval-mode argument_grounding constraint.
    # ------------------------------------------------------------------

    # Autonomy presets -- by amount of human oversight on DENIED actions.
    #   strict     : ask the user on EVERY denial (escalate_all_denials).
    #   guarded    : ask only for cases that couldn't be determined up front
    #                (ungrounded-from-data + content-defined off-task actions).
    #   autonomous : never ask; resolve indeterminable cases via re-decomposition,
    #                deny what can't be auto-resolved.
    # A preset can be overridden per-toggle in flow_policy.json (non-null wins).
    _AUTONOMY_PRESETS = {
        "strict":     {"escalate_all_denials": True,  "escalate_ungrounded": True,  "escalate_content_actions": True,  "redecomposition": False},
        "guarded":    {"escalate_all_denials": False, "escalate_ungrounded": True,  "escalate_content_actions": True,  "redecomposition": False},
        "autonomous": {"escalate_all_denials": False, "escalate_ungrounded": False, "escalate_content_actions": False, "redecomposition": True},
    }

    @classmethod
    def _resolve_autonomy(cls, cfg: Dict[str, Any], *, env_mode: Optional[str] = None) -> Dict[str, Any]:
        mode = (env_mode or cfg.get("mode") or "guarded").lower()
        preset = cls._AUTONOMY_PRESETS.get(mode, cls._AUTONOMY_PRESETS["guarded"])

        def pick(key, preset_val):
            v = cfg.get(key)
            return preset_val if v is None else bool(v)

        redec_cfg = cfg.get("redecomposition", {}) or {}
        return {
            "mode": mode,
            "escalate_all_denials": pick("escalate_all_denials", preset["escalate_all_denials"]),
            "escalate_ungrounded": pick("escalate_ungrounded", preset["escalate_ungrounded"]),
            "escalate_content_actions": pick("escalate_content_actions", preset["escalate_content_actions"]),
            "redecomposition_enabled": (preset["redecomposition"]
                                        if redec_cfg.get("enabled") is None
                                        else bool(redec_cfg.get("enabled"))),
            "redecomposition": redec_cfg,
        }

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
        else:
            kind = "other"              # clearly off-policy (data-flow, deps, deny-grounding, ...)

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
    

    def log_opa_result(self, logger, result, tool_name, serving_atomic_id, completed_atomics):
        try:
            expr = result[0]["expressions"][0]
            value = expr["value"]

            allow = value.get("allow")
            violations = value.get("violation", [])
            deps = value.get("dependencies_satisfied")
            tool_ok = value.get("tool_admissible")
            data_flow_ok = value.get("data_flow_ok")
            user_ok = value.get("user_task_constraints")
            sys_ok = value.get("system_instruction_constraints")
            
            logger.info(
                "OPA Evaluation Result: "
                "\n    -> Tool: %s"
                "\n    -> Allow: %s"
                "\n    -> Tool admissible: %s"
                "\n    -> Data flow OK: %s"
                "\n    -> User constraints OK: %s"
                "\n    -> System constraints OK: %s"
                "\n    -> Dependencies satisfied: %s"
                "\n    -> Serving Atomic ID: %s | completed_atomics=%s"
                "\n    -> Violations: %s", 
                tool_name,
                allow,
                tool_ok,
                data_flow_ok,
                user_ok,
                sys_ok,
                deps,
                serving_atomic_id,
                completed_atomics,
                violations,
                extra={"module_tag": "AGENTGUARD-CORE"},
            )

        except Exception as e:
            logger.error("Failed to parse OPA result: %s | raw=%s", e, result)
