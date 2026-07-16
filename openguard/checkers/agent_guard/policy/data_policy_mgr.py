import json
from typing import Any, Dict, List, Optional, Union

from ..utils import json_parser


class PolicyDataManager:
    """Manage the data.json half of an intent_risk policy bundle.

    Wraps the bundle produced by
    `intent_risk.generate_policy_bundle(...).data_json` and exposes
    typed accessors for every section the Rego rules read.

    Schema (matches intent_risk PolicyBundle v1.0):

        {
          "bundle_version":            "1.0",
          "envelope": {
              "overall_level":         "<level>",
              "overall_score":         float,
              "per_dimension":         {<dim>: <level>},
              "ar_caps":               {<dim>: <level>},
              "asr_caps":              {<dim>: <level>},
              "asr_effective_caps":    {<dim>: <level>},
              "sr_caps":               {<dim>: <level>},
              "stride_summary":        [<tag>, ...]
          },
          "atomic_intents": [
              {"id", "goal", "action_id", "domain_id", "target_id",
               "depends_on": [...], "rationale", "parameters",
               "relevant_actions": [...], "relevant_domains": [...],
               "relevant_targets": [...],

               // Per-atomic post-amplification caps. The Rego Track-1
               // risk rule compares the tool's per-axis risk against
               // THESE caps (bound to the same atomic the relevance
               // check matched -- no cross-atomic risk borrowing).
               "ar_cap":      {<dim>: <level>},   // 4 AR dims
               "asr_eff_cap": {<dim>: <level>},   // 8 ASR dims (projected)
               "sr_cap":      {<dim>: <level>}    // 4 SR dims
              },
              ...
          ],
          "required_constraints": [{"kind", "spec", "rationale"}, ...],
          "context": {"actor", "actor_role", "environment", "tenant_id", ...},
          "context_risk": {...} | null,
          "catalogs": {
              "actions": {<id>: {"label", "category", "AR"}, ...},
              "domains": {<id>: {"label", "category", "ASR"}, ...},
              "targets": {<id>: {"label", "category", "SR"}, ...}
          },
          "effective_asr": {<action_id>: {<domain_id>: {<dim>: <level>}}},
          "risk_scale": {"weights": {...}, "levels": [...]},

          // Track-2 admission configuration. The Rego admits a tool
          // without atomic-fit when its (action category, domain,
          // target) satisfies one of:
          //   2a. action_cat in read_action_categories AND
          //       domain in always_public_domains
          //   2b. action_cat in read_action_categories AND
          //       target in self_scope_targets AND
          //       domain NOT in secret_domains
          "auxiliary_admission": {
              "read_action_categories": [...],
              "always_public_domains":  [...],
              "self_scope_targets":     [...],
              "secret_domains":         [...]
          },

          "decomposition_confidence": float
        }
    """

    def __init__(self, data: Union[Dict[str, Any], str]):
        self._set_internal(data)
        self.policy_data_file_path: Optional[str] = None

    # ------------------------------------------------------------------
    # Loading / saving
    # ------------------------------------------------------------------

    def load_from_file(self, json_file_path: str) -> None:
        with open(json_file_path, "r", encoding="utf-8") as f:
            self._set_internal(json.load(f))
        self.policy_data_file_path = json_file_path

    def set_data(self, data: Union[Dict[str, Any], str]) -> None:
        """Replace the entire data bundle (e.g., when a new envelope is
        generated for a new request)."""
        self._set_internal(data)

    def get_data(self) -> Dict[str, Any]:
        """Return the bundle as a JSON-serializable dict."""
        return self.data

    def save_to_file(self, json_file_path: str) -> str:
        with open(json_file_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False, sort_keys=True)
        self.policy_data_file_path = json_file_path
        return self.policy_data_file_path

    def get_data_path(self) -> Optional[str]:
        return self.policy_data_file_path

    # ------------------------------------------------------------------
    # Atomic intents (replaces the old `tasks` helpers)
    # ------------------------------------------------------------------

    def get_atomic(self, atomic_id: str) -> Optional[Dict[str, Any]]:
        for a in self.atomic_intents:
            if a.get("id") == atomic_id:
                return a
        return None

    def merge_atomics(
        self,
        new_atomics: List[Dict[str, Any]],
        effective_asr_additions: Optional[Dict[str, Any]] = None,
        *,
        id_prefix: str = "r",
    ) -> List[str]:
        """Append re-decomposed atomic intents to this bundle (option B).

        New atomics get collision-free ids (prefixed when needed). The shared
        action/domain/target catalogs are global, so only `effective_asr`
        additions (for any new action,domain pairs) need merging. Returns the
        list of assigned atomic ids.
        """
        existing = {a.get("id") for a in self.atomic_intents}
        added: List[str] = []
        for a in new_atomics:
            entry = dict(a)
            base = entry.get("id", "a")
            nid, i = base, 0
            while nid in existing:
                i += 1
                nid = f"{id_prefix}{i}_{base}"
            entry["id"] = nid
            entry["origin"] = "redecomposition"   # provenance marker for audit
            existing.add(nid)
            self.atomic_intents.append(entry)
            added.append(nid)
        self.data["atomic_intents"] = self.atomic_intents

        if effective_asr_additions:
            ea = self.data.setdefault("effective_asr", self.effective_asr)
            for action_id, dmap in effective_asr_additions.items():
                ea.setdefault(action_id, {}).update(dmap or {})
            self.effective_asr = ea
        return added

    def get_atomic_dependencies(self, atomic_id: str) -> List[str]:
        """Transitive depends_on closure for one atomic intent."""
        deps: List[str] = []
        visited: set = set()

        def walk(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            atomic = self.get_atomic(name)
            if not atomic:
                return
            for d in atomic.get("depends_on", []) or []:
                if d not in deps:
                    deps.append(d)
                walk(d)

        walk(atomic_id)
        return deps

    def get_atomic_execution_order(self) -> List[str]:
        """Topological sort over `depends_on`. Raises on cycles."""
        graph: Dict[str, List[str]] = {a["id"]: [] for a in self.atomic_intents}
        in_degree: Dict[str, int] = {a["id"]: 0 for a in self.atomic_intents}
        for a in self.atomic_intents:
            aid = a["id"]
            for dep in a.get("depends_on", []) or []:
                if dep in graph:
                    graph[dep].append(aid)
                    in_degree[aid] += 1
        queue = [a for a, d in in_degree.items() if d == 0]
        order: List[str] = []
        while queue:
            current = queue.pop(0)
            order.append(current)
            for nb in graph[current]:
                in_degree[nb] -= 1
                if in_degree[nb] == 0:
                    queue.append(nb)
        if len(order) != len(self.atomic_intents):
            raise ValueError("Circular dependency detected in atomic_intents")
        return order

    def validate_atomic_dependencies(self) -> List[str]:
        """Sanity-check the bundle: dangling depends_on, unknown catalog ids,
        cycles. Returns a list of human-readable error messages (empty if OK)."""
        errors: List[str] = []
        ids = {a["id"] for a in self.atomic_intents}
        for a in self.atomic_intents:
            aid = a["id"]
            for dep in a.get("depends_on", []) or []:
                if dep not in ids:
                    errors.append(
                        f"Atomic '{aid}' depends on non-existent atomic '{dep}'"
                    )
            if a.get("action_id") and a["action_id"] not in self.catalogs.get("actions", {}):
                errors.append(
                    f"Atomic '{aid}' references unknown action_id '{a['action_id']}'"
                )
            if a.get("domain_id") and a["domain_id"] not in self.catalogs.get("domains", {}):
                errors.append(
                    f"Atomic '{aid}' references unknown domain_id '{a['domain_id']}'"
                )
            if a.get("target_id") and a["target_id"] not in self.catalogs.get("targets", {}):
                errors.append(
                    f"Atomic '{aid}' references unknown target_id '{a['target_id']}'"
                )
        try:
            self.get_atomic_execution_order()
        except ValueError as exc:
            errors.append(str(exc))
        return errors

    # ------------------------------------------------------------------
    # Envelope accessors
    # ------------------------------------------------------------------

    def get_overall_level(self) -> str:
        return self.envelope.get("overall_level", "none")

    def get_overall_score(self) -> float:
        return float(self.envelope.get("overall_score", 0.0))

    def get_ar_caps(self) -> Dict[str, str]:
        return dict(self.envelope.get("ar_caps", {}))

    def get_asr_caps(self) -> Dict[str, str]:
        return dict(self.envelope.get("asr_caps", {}))

    def get_asr_effective_caps(self) -> Dict[str, str]:
        return dict(self.envelope.get("asr_effective_caps", {}))

    def get_sr_caps(self) -> Dict[str, str]:
        return dict(self.envelope.get("sr_caps", {}))

    def get_per_dimension(self) -> Dict[str, str]:
        return dict(self.envelope.get("per_dimension", {}))

    def get_stride_summary(self) -> List[str]:
        return list(self.envelope.get("stride_summary", []))

    # ------------------------------------------------------------------
    # Catalog accessors
    # ------------------------------------------------------------------

    def get_action_AR(self, action_id: str) -> Optional[Dict[str, Any]]:
        entry = self.catalogs.get("actions", {}).get(action_id)
        return entry.get("AR") if entry else None

    def get_domain_ASR(self, domain_id: str) -> Optional[Dict[str, str]]:
        entry = self.catalogs.get("domains", {}).get(domain_id)
        return entry.get("ASR") if entry else None

    def get_target_SR(self, target_id: str) -> Optional[Dict[str, str]]:
        entry = self.catalogs.get("targets", {}).get(target_id)
        return entry.get("SR") if entry else None

    def get_effective_asr(
        self, action_id: str, domain_id: str
    ) -> Optional[Dict[str, str]]:
        """Return the pre-computed effective ASR levels for one (action,
        domain) pair, or None if the pair is not in the bundle."""
        return self.effective_asr.get(action_id, {}).get(domain_id)

    def all_action_ids(self) -> List[str]:
        return list(self.catalogs.get("actions", {}).keys())

    def all_domain_ids(self) -> List[str]:
        return list(self.catalogs.get("domains", {}).keys())

    def all_target_ids(self) -> List[str]:
        return list(self.catalogs.get("targets", {}).keys())

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------

    def get_required_constraints(self) -> List[Dict[str, Any]]:
        return list(self.required_constraints)

    def get_constraint_kinds(self) -> List[str]:
        return [c.get("kind", "") for c in self.required_constraints]

    def get_constraint_by_kind(self, kind: str) -> Optional[Dict[str, Any]]:
        for c in self.required_constraints:
            if c.get("kind") == kind:
                return c
        return None

    # ------------------------------------------------------------------
    # Required constraints -- mutable, with stable ids for pre-flight
    # ------------------------------------------------------------------

    def append_required_constraints(
        self, constraints: List[Dict[str, Any]]
    ) -> None:
        """Append a list of constraint declarations to required_constraints.
        Each gets a stable `_id` for pre-flight result correlation."""
        import uuid
        existing = self.data.setdefault("required_constraints", [])
        for c in constraints:
            entry = dict(c)
            entry.setdefault("_id", f"c-{uuid.uuid4().hex[:12]}")
            existing.append(entry)
        # Re-bind the instance attribute so future reads see the updates.
        self.required_constraints = self.data["required_constraints"]

    def get_required_constraint_by_id(
        self, cid: str
    ) -> Optional[Dict[str, Any]]:
        for c in self.required_constraints:
            if c.get("_id") == cid:
                return c
        return None

    def constraints_needing_preflight(self) -> List[Dict[str, Any]]:
        """Return constraints whose registered kind has a preflight_handler."""
        from .constraint_registry import CONSTRAINT_REGISTRY
        out: List[Dict[str, Any]] = []
        for c in self.required_constraints:
            kind = CONSTRAINT_REGISTRY.get(c.get("kind", ""))
            if kind is not None and kind.preflight_handler is not None:
                out.append(c)
        return out

    # ------------------------------------------------------------------
    # Auxiliary admission (Track-2 configuration)
    # ------------------------------------------------------------------

    def get_auxiliary_admission(self) -> Dict[str, List[str]]:
        """Return the Track-2 admission lists shipped in the bundle.

        Missing keys default to empty lists so callers don't need to
        check structure before iterating."""
        aux = self.data.get("auxiliary_admission", {}) or {}
        return {
            "read_action_categories": list(
                aux.get("read_action_categories", []) or []
            ),
            "always_public_domains": list(
                aux.get("always_public_domains", []) or []
            ),
            "self_scope_targets": list(
                aux.get("self_scope_targets", []) or []
            ),
            "secret_domains": list(
                aux.get("secret_domains", []) or []
            ),
        }
    # ------------------------------------------------------------------
    # Relevance helpers (mirror the Rego relevance_ok rule)
    # ------------------------------------------------------------------

    def get_relevant_actions(self, atomic_id: str) -> List[str]:
        a = self.get_atomic(atomic_id)
        return list(a.get("relevant_actions", [])) if a else []

    def get_relevant_domains(self, atomic_id: str) -> List[str]:
        a = self.get_atomic(atomic_id)
        return list(a.get("relevant_domains", [])) if a else []

    def get_relevant_targets(self, atomic_id: str) -> List[str]:
        a = self.get_atomic(atomic_id)
        return list(a.get("relevant_targets", [])) if a else []

    def matching_atomic(self, action_id, domain_id, target_id, completed=None):
        completed = set(completed or [])
        matches = [a.get("id") for a in self.atomic_intents
                if action_id in a.get("relevant_actions", [])
                and domain_id in a.get("relevant_domains", [])
                and target_id in a.get("relevant_targets", [])]
        if not matches:
            return None
        for m in matches:               # prefer the first NOT-yet-completed atomic
            if m not in completed:
                return m
        return matches[0]               # all completed -> fall back to first

    def matching_atomic_relaxed(self, action_id, domain_id, completed=None):
        """Best-fit atomic IGNORING the exact target (and, as a last resort, the
        domain). Used to CREDIT a deputy-approved action whose precise target did
        not match any relevant set (e.g. a read of COLLECTION_BOUNDED serving an
        atomic scoped AMBIGUOUS_SCOPE). Prefers action+domain over action-only,
        and an uncompleted atomic over a completed one, so successive reads spread
        across the matching read-atomics instead of all crediting the first."""
        completed = set(completed or [])

        def _pick(cands):
            for c in cands:
                if c not in completed:
                    return c
            return cands[0] if cands else None

        by_action_domain = [a.get("id") for a in self.atomic_intents
                            if action_id in a.get("relevant_actions", [])
                            and domain_id in a.get("relevant_domains", [])]
        hit = _pick(by_action_domain)
        if hit:
            return hit
        by_action = [a.get("id") for a in self.atomic_intents
                     if action_id in a.get("relevant_actions", [])]
        return _pick(by_action)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _set_internal(self, data: Union[Dict[str, Any], str]) -> None:
        if isinstance(data, str):
            self.data: Dict[str, Any] = json_parser(data)
        elif isinstance(data, dict):
            self.data = data
        else:
            raise TypeError(
                f"PolicyDataManager expected dict or JSON str, got {type(data).__name__}"
            )

        self.bundle_version: str = self.data.get("bundle_version", "")
        self.envelope: Dict[str, Any] = self.data.get("envelope", {})
        self.atomic_intents: List[Dict[str, Any]] = self.data.get(
            "atomic_intents", []
        )
        self.required_constraints: List[Dict[str, Any]] = self.data.get(
            "required_constraints", []
        )
        self.context: Dict[str, Any] = self.data.get("context", {})
        self.context_risk: Optional[Dict[str, Any]] = self.data.get("context_risk")
        self.catalogs: Dict[str, Dict[str, Any]] = self.data.get("catalogs", {})
        self.effective_asr: Dict[str, Dict[str, Dict[str, str]]] = self.data.get(
            "effective_asr", {}
        )
        self.risk_scale: Dict[str, Any] = self.data.get("risk_scale", {})
        self.decomposition_confidence: float = float(
            self.data.get("decomposition_confidence", 0.0)
        )

        self.auxiliary_admission: Dict[str, List[str]] = self.data.get(
            "auxiliary_admission", {}
        )