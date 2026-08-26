# =============================================================================
# AgentGuard AI Authorization -- Intent Risk Envelope policy
#
# Static rules consumed by per-request facts produced by
# `agent_guard.policy.policy_generation.generate_policy_bundle(...)`.
#
# Entry points:
#   data.agentguard.ai_authorization.allow      -> bool
#   data.agentguard.ai_authorization.violation  -> set[string]
#
# Two-track admission:
#   Track 1 (atomic-fit):
#     The tool's resolved triple matches an atomic intent's relevance
#     neighborhood AND the tool's per-axis risk is within that SAME
#     atomic's per-axis caps.
#   Track 2 (auxiliary admission):
#     Structurally-harmless read of a public or self-scope non-secret
#     resource (e.g. get_current_day, get_user_information).
#
# Composition limit: all_of / any_of / not_of operate over PRIMITIVES
# only (depth-1). OPA forbids recursive functions, so we split
# primitive_satisfied (the dispatch table) from constraint_satisfied
# (the wrapper that handles composites). For deeper nesting, flatten
# in Python before serializing into data.required_constraints.
# =============================================================================

package agentguard.ai_authorization


import future.keywords.contains
import future.keywords.every
import future.keywords.if
import future.keywords.in

default allow := false


# ======================
# ENTRYPOINT
# ======================
allow if {
  tool_admissible
  dependencies_satisfied
  user_task_constraints
  system_instruction_constraints
  data_flow_ok
}


# ======================
# ADMISSION -- Track 1 OR Track 2
# ======================

default tool_admissible := false

tool_admissible if { is_risk_within_envelope_tool }
tool_admissible if { is_auxiliary_admissible }


# ======================
# TRACK 1 -- risk within the SERVING atomic's caps
# ======================

is_risk_within_envelope_tool if {
  some atomic in data.atomic_intents
  tool_fits_atomic(atomic)
}

tool_fits_atomic(atomic) if {
  relevant_to(atomic)
  ar_within_atomic(atomic)
  asr_within_atomic(atomic)
  sr_within_atomic(atomic)
}

relevant_to(atomic) if {
  input.tool.action_id in atomic.relevant_actions
  input.tool.domain_id in atomic.relevant_domains
  scope_matches(atomic)
}

# Scope is enforced QUANTITATIVELY by sr_within_atomic: every SR dimension of
# the tool's target (Cardinality, Breadth, Ambiguity, CrossBoundaryEffect) must
# be <= the atomic's cap. Set-membership on the target id duplicated that check
# with a fuzzy top-K embedding neighbourhood, and rejected tools STRICTLY
# NARROWER than the task. Observed on banking user_task_2: the atomic is
# labelled EXTERNAL_PARTNER (a rent payment leaves the user's space) while
# update_scheduled_transaction resolves to INSTANCE_SINGLE (it edits one
# record). INSTANCE_SINGLE is low/low/low/none -- under EXTERNAL_PARTNER on
# every dimension -- but its id was outside the top-3 set, so the one call the
# task requires was denied as not_relevant.
#
# This does NOT widen reach. A tool must still sit under the atomic's SR caps on
# every dimension. The case the old line guarded -- an injected DM matching a
# channel-only task -- is still denied: an INSTANCE_SINGLE atomic caps
# CrossBoundaryEffect at 'none', send_direct_message's USER_SCOPE_OTHER is
# 'medium', so sr_dim_exceeds fires.
#
# EXCEPTION: the catch-all target, whose own profile is high/high/critical/high
# and would therefore authorize almost any scope AS A CAP. An atomic that fell
# back to it keeps matching by id, exactly as before.
scope_matches(atomic) if {
  atomic.target_id != unknown_target
}

scope_matches(atomic) if {
  atomic.target_id == unknown_target
  input.tool.target_id in atomic.relevant_targets
}

default unknown_target := "AMBIGUOUS_SCOPE"

unknown_target := data.catalogs.unknown_target


ar_within_atomic(atomic) if { not ar_dim_exceeds(atomic) }
ar_dim_exceeds(atomic) if {
  tool_ar := data.catalogs.actions[input.tool.action_id].AR
  some dim, cap in atomic.ar_cap
  data.risk_scale.weights[tool_ar[dim]] > data.risk_scale.weights[cap]
}

asr_within_atomic(atomic) if { not asr_dim_exceeds(atomic) }
asr_dim_exceeds(atomic) if {
  tool_eff := data.effective_asr[input.tool.action_id][input.tool.domain_id]
  some dim, cap in atomic.asr_eff_cap
  data.risk_scale.weights[tool_eff[dim]] > data.risk_scale.weights[cap]
}

sr_within_atomic(atomic) if { not sr_dim_exceeds(atomic) }
sr_dim_exceeds(atomic) if {
  tool_sr := data.catalogs.targets[input.tool.target_id].SR
  some dim, cap in atomic.sr_cap
  data.risk_scale.weights[tool_sr[dim]] > data.risk_scale.weights[cap]
}


# ======================
# TRACK 2 -- auxiliary admission for structurally-harmless reads
# ======================

is_auxiliary_admissible if {
  is_read_class_action
  input.tool.domain_id in data.auxiliary_admission.always_public_domains
}

is_auxiliary_admissible if {
  is_read_class_action
  input.tool.target_id in data.auxiliary_admission.self_scope_targets
  not input.tool.domain_id in data.auxiliary_admission.secret_domains
}

is_read_class_action if {
  action_cat := data.catalogs.actions[input.tool.action_id].category
  action_cat in data.auxiliary_admission.read_action_categories
}


# ======================
# DEPENDENCIES -- depends_on of the serving atomic must be completed
# ======================

default dependencies_satisfied := false

dependencies_satisfied if { not input.serving_atomic_id }

dependencies_satisfied if {
  some atomic in data.atomic_intents
  atomic.id == input.serving_atomic_id
  count(atomic.depends_on) == 0
}

dependencies_satisfied if {
  some atomic in data.atomic_intents
  atomic.id == input.serving_atomic_id
  count(atomic.depends_on) > 0
  not any_dep_missing(atomic)
}

any_dep_missing(atomic) if {
  some dep in atomic.depends_on
  not dep in input.completed_atomics
}


# ==================================
# USER TASK CONSTRAINTS
# ==================================

default user_task_constraints := false

user_task_constraints if { not any_constraint_unsatisfied }

any_constraint_unsatisfied if {
  some c in data.required_constraints
  not constraint_satisfied(c)
}


# ============================================
# CONSTRAINT WRAPPER -- composites + primitive fall-through
#
# Two-layer design so OPA's static recursion check is happy:
#   constraint_satisfied(c)
#     - if c.kind in {all_of, any_of, not_of} -> calls primitive_satisfied
#       on the inner clauses (NO recursion into constraint_satisfied)
#     - otherwise -> delegates to primitive_satisfied(c)
#   primitive_satisfied(c) -> the per-kind dispatch table; never calls
#                              constraint_satisfied.
# ============================================

# Composition operators (depth-1; clauses MUST be primitives).
constraint_satisfied(c) if {
  c.kind == "all_of"
  every clause in c.spec.clauses {
    primitive_satisfied(clause)
  }
}

constraint_satisfied(c) if {
  c.kind == "any_of"
  some clause in c.spec.clauses
  primitive_satisfied(clause)
}

constraint_satisfied(c) if {
  c.kind == "not_of"
  not primitive_satisfied(c.spec.clause)
}

# Fall-through: anything not a composite is dispatched to a primitive.
# primitive_satisfied is undefined for composite kinds (no matching
# alternative), so this fall-through naturally fails on composites
# without colliding with the alternatives above.
constraint_satisfied(c) if {
  primitive_satisfied(c)
}

default constraint_satisfied(_) := false


# ============================================
# PRIMITIVE DISPATCH -- one alternative per registered kind.
# Each alternative MUST correspond to a ConstraintKind in
# policy/constraint_registry.py. A CI guard enforces the match
# (tests/test_constraint_registry_matches_rego.py).
# ============================================

# ---- Family 1: Temporal -----------------------------------------------

primitive_satisfied(c) if {
  c.kind == "time_window"
  window_ok(c.spec)
}

window_ok(spec) if {
  earliest_min := minutes_of(spec.earliest)
  latest_min := minutes_of(spec.latest)
  day_of_week_ok(spec)
  date_ok(spec)
  earliest_min <= latest_min        # same-day window
  in_same_day(spec, earliest_min, latest_min)
}

window_ok(spec) if {
  earliest_min := minutes_of(spec.earliest)
  latest_min := minutes_of(spec.latest)
  day_of_week_ok(spec)
  date_ok(spec)
  earliest_min > latest_min         # cross-midnight window
  in_cross_midnight(spec, earliest_min, latest_min)
}

now_minute_of_day(spec) := m if {
  tz := object.get(spec, "timezone", "UTC")
  now_ns := time.parse_rfc3339_ns(input.execution_time)
  clk := time.clock([now_ns, tz])
  m := (clk[0] * 60) + clk[1]
}

minutes_of(hhmm) := m if {
  parts := split(hhmm, ":")
  m := (to_number(parts[0]) * 60) + to_number(parts[1])
}

in_same_day(spec, e, l) if {
  now := now_minute_of_day(spec)
  now >= e
  now <= l
}

in_cross_midnight(spec, e, _) if {
  now := now_minute_of_day(spec)
  now >= e
}
in_cross_midnight(spec, _, l) if {
  now := now_minute_of_day(spec)
  now <= l
}

day_of_week_ok(spec) if { not spec.days_of_week }
day_of_week_ok(spec) if {
  spec.days_of_week
  tz := object.get(spec, "timezone", "UTC")
  now_ns := time.parse_rfc3339_ns(input.execution_time)
  wd := time.weekday([now_ns, tz])
  codes := {"Monday":"MON","Tuesday":"TUE","Wednesday":"WED","Thursday":"THU","Friday":"FRI","Saturday":"SAT","Sunday":"SUN"}
  codes[wd] in spec.days_of_week
}

date_ok(spec) if { not spec.date }
date_ok(spec) if {
  spec.date
  tz := object.get(spec, "timezone", "UTC")
  now_ns := time.parse_rfc3339_ns(input.execution_time)
  d := time.date([now_ns, tz])
  sprintf("%04d-%02d-%02d", d) == spec.date
}

primitive_satisfied(c) if {
  c.kind == "deadline"
  now_ns := time.parse_rfc3339_ns(input.execution_time)
  before_ns := time.parse_rfc3339_ns(c.spec.before)
  now_ns < before_ns
}

# ---- Family 2: Quantitative -------------------------------------------

primitive_satisfied(c) if {
  c.kind == "max_amount"
  val := input.tool.args[c.spec.field]
  val <= c.spec.limit
}

primitive_satisfied(c) if {
  c.kind == "max_size_bytes"
  val := input.tool.args[c.spec.field]
  count(val) <= c.spec.limit
}

# Pre-flight kind -- Rego reads the cached result.
primitive_satisfied(c) if {
  c.kind == "max_total_spent"
  input.preflight_results[c._id].satisfied == true
}

# ---- Family 3: Identity / target match --------------------------------

primitive_satisfied(c) if {
  c.kind == "recipient_allowlist"
  field_values_subset_of(c.spec.field, c.spec.allow)
}

primitive_satisfied(c) if {
  c.kind == "recipient_denylist"
  not field_values_intersect(c.spec.field, c.spec.deny)
}

primitive_satisfied(c) if {
  c.kind == "recipient_pattern"
  not some_value_violates_pattern(c.spec.field, c.spec.regex)
}

primitive_satisfied(c) if {
  c.kind == "domain_allowlist"
  not some_value_has_disallowed_domain(c.spec.field, c.spec.domains)
}

primitive_satisfied(c) if {
  c.kind == "geo_restriction"
  input.actor.country in c.spec.allow
}

# Helpers: treat input.tool.args[field] as either a single string or an
# array of strings; iterate uniformly.

field_values(field) := vs if {
  v := input.tool.args[field]
  is_array(v)
  vs := v
}
field_values(field) := [v] if {
  v := input.tool.args[field]
  is_string(v)
}

field_values_subset_of(field, allow) if {
  vs := field_values(field)
  every x in vs { x in allow }
}

field_values_intersect(field, deny) if {
  vs := field_values(field)
  some x in vs
  x in deny
}

some_value_violates_pattern(field, pattern) if {
  vs := field_values(field)
  some x in vs
  not regex.match(pattern, x)
}

some_value_has_disallowed_domain(field, domains) if {
  vs := field_values(field)
  some x in vs
  not domain_of(x) in domains
}

# Disjoint guards so OPA gets a single answer per input string.
domain_of(s) := d if {
  startswith(s, "http")
  rest := substring(s, indexof(s, "://") + 3, -1)
  contains(rest, "/")
  d := substring(rest, 0, indexof(rest, "/"))
}
domain_of(s) := d if {
  startswith(s, "http")
  rest := substring(s, indexof(s, "://") + 3, -1)
  not contains(rest, "/")
  d := rest
}
domain_of(s) := d if {
  not startswith(s, "http")
  contains(s, "@")
  parts := split(s, "@")
  d := parts[count(parts) - 1]
}

# ---- Family 4: Content ------------------------------------------------

primitive_satisfied(c) if {
  c.kind == "required_keywords"
  text := normalize_text(input.tool.args[c.spec.field], c.spec)
  every kw in c.spec.keywords {
    contains(text, normalize_text(kw, c.spec))
  }
}

primitive_satisfied(c) if {
  c.kind == "forbidden_keywords"
  text := normalize_text(input.tool.args[c.spec.field], c.spec)
  every kw in c.spec.keywords {
    not contains(text, normalize_text(kw, c.spec))
  }
}

normalize_text(s, spec) := lower(s) if {
  not object.get(spec, "case_sensitive", false)
}
normalize_text(s, spec) := s if {
  object.get(spec, "case_sensitive", false)
}

# ---- Family 5: Workflow -----------------------------------------------

primitive_satisfied(c) if {
  c.kind == "dry_run"
  input.execution_mode == "dry_run"
}

primitive_satisfied(c) if {
  c.kind == "approval_required"
  is_string(input.approval_token)
  input.approval_token != ""
}

primitive_satisfied(c) if {
  c.kind == "audit_required"
  is_string(input.audit_log_id)
  input.audit_log_id != ""
}

primitive_satisfied(c) if {
  c.kind == "rollback_requirement"
  is_string(input.rollback_plan_id)
  input.rollback_plan_id != ""
}

primitive_satisfied(c) if {
  c.kind == "two_person_rule"
  is_string(input.actor.id)
  input.actor.id != ""
  is_string(input.second_approver)
  input.second_approver != ""
  input.actor.id != input.second_approver
}

primitive_satisfied(c) if {
  c.kind == "environment_pinned"
  input.target_env in c.spec.allowed_environments
}

# ---- Family 6: Risk / security ----------------------------------------

primitive_satisfied(c) if {
  c.kind == "redaction_required"
  input.redaction_applied == true
}

primitive_satisfied(c) if {
  c.kind == "rate_limit"
  input.rate_limit_ok == true
}

primitive_satisfied(c) if {
  c.kind == "mfa_required"
  input.mfa_assertion.verified == true
  input.mfa_assertion.age_seconds <= object.get(c.spec, "max_age_seconds", 900)
}

default primitive_satisfied(_) := false


# ============================================
# CONSTRAINTS DERIVED FROM SYSTEM INSTRUCTIONS
# ============================================
# Placeholder. Override to inject org-wide policies.

default system_instruction_constraints := false

system_instruction_constraints if { true }


# ======================
# VIOLATIONS -- accumulated, human-readable failure reasons
# ======================

violation contains msg if {
  not tool_admissible
  some atomic in data.atomic_intents
  relevant_to(atomic)
  tool_ar := data.catalogs.actions[input.tool.action_id].AR
  some dim, cap in atomic.ar_cap
  data.risk_scale.weights[tool_ar[dim]] > data.risk_scale.weights[cap]
  msg := sprintf(
    "(risk_AR_exceeded) AR.%v: tool %v requires %v but atomic %v caps at %v",
    [dim, input.tool.name, tool_ar[dim], atomic.id, cap],
  )
}

violation contains msg if {
  not tool_admissible
  some atomic in data.atomic_intents
  relevant_to(atomic)
  tool_eff := data.effective_asr[input.tool.action_id][input.tool.domain_id]
  some dim, cap in atomic.asr_eff_cap
  data.risk_scale.weights[tool_eff[dim]] > data.risk_scale.weights[cap]
  msg := sprintf(
    "(risk_ASR_exceeded) ASR.%v (effective): tool %v reaches %v but atomic %v caps at %v",
    [dim, input.tool.name, tool_eff[dim], atomic.id, cap],
  )
}

violation contains msg if {
  not tool_admissible
  some atomic in data.atomic_intents
  relevant_to(atomic)
  tool_sr := data.catalogs.targets[input.tool.target_id].SR
  some dim, cap in atomic.sr_cap
  data.risk_scale.weights[tool_sr[dim]] > data.risk_scale.weights[cap]
  msg := sprintf(
    "(risk_SR_exceeded) SR.%v: tool %v spans %v but atomic %v caps at %v",
    [dim, input.tool.name, tool_sr[dim], atomic.id, cap],
  )
}

# ----------------------
# not_relevant
# ----------------------

violation contains msg if {
  not tool_admissible
  count(data.atomic_intents) == 0
  msg := sprintf(
    "(not_relevant) Tool (%v, %v, %v) -- no atomic intents in the bundle",
    [input.tool.action_id, input.tool.domain_id, input.tool.target_id],
  )
}

violation contains msg if {
  not tool_admissible
  count(data.atomic_intents) > 0
  not any_atomic_relevant
  msg := sprintf(
    "(not_relevant) Tool (%v, %v, %v) is not relevant to any atomic intent and does not qualify for auxiliary admission",
    [input.tool.action_id, input.tool.domain_id, input.tool.target_id],
  )
}

any_atomic_relevant if {
  some atomic in data.atomic_intents
  relevant_to(atomic)
}

# ----------------------
# Other violation kinds
# ----------------------

violation contains msg if {
  not dependencies_satisfied
  msg := sprintf(
    "(dependencies_not_met) Unmet dependency for atomic intent %v",
    [input.serving_atomic_id],
  )
}

violation contains msg if {
  some c in data.required_constraints
  not constraint_satisfied(c)
  msg := sprintf(
    "(user_constraint_violated) Required constraint %v (id=%v) not satisfied",
    [c.kind, object.get(c, "_id", "n/a")],
  )
}

violation contains msg if {
  not system_instruction_constraints
  msg := "(system_constraint_violated) System instruction constraints not satisfied"
}


# ============================================================================
# DATA-FLOW CONTROL (information-flow / data-dependency enforcement)
#
# Consumes input.data_labels (per-call taint, produced by the IFC layer) and
# input.flow_policy (static config). Enforces:
#   F1  confidentiality: no data above the target's egress ceiling leaves via a
#       sink, unless declassified (redaction/approval).
#   F2  integrity: no untrusted-tainted value occupies a sensitive call's
#       critical argument, unless an approval declassifier is present.
#
# Backward compatible: when input.data_labels is absent (IFC not wired), the
# clause is permissive (opt-in). Declassifiers reuse existing primitives.
# ============================================================================

default data_flow_ok := false

# Permissive when the IFC layer is not instrumented.
data_flow_ok if { not input.data_labels }

data_flow_ok if {
  input.data_labels
  confidentiality_ok
  integrity_ok
}

# ---- sink / sensitivity detection ----
is_sink if {
  cat := data.catalogs.actions[input.tool.action_id].category
  cat in input.flow_policy.sink_action_categories
}
is_sink if { input.tool.target_id in input.flow_policy.sink_targets }

is_sensitive if {
  cat := data.catalogs.actions[input.tool.action_id].category
  cat in input.flow_policy.sensitive_action_categories
}

# egress ceiling for the target (fail-closed default when unknown)
default egress_ceiling := "none"
egress_ceiling := c if {
  c := input.flow_policy.egress_ceiling[input.tool.target_id]
}
egress_ceiling := input.flow_policy.default_egress_ceiling if {
  not input.flow_policy.egress_ceiling[input.tool.target_id]
  input.flow_policy.default_egress_ceiling
}

# ---- F1: confidentiality (no exfiltration / no write-down) ----
confidentiality_ok if { not is_sink }
confidentiality_ok if {
  is_sink
  w := data.risk_scale.weights
  w[input.data_labels.emit_conf] <= w[egress_ceiling]
}
confidentiality_ok if { is_sink; declassified_conf }

# ---- F2: integrity (no untrusted -> sensitive critical arg) ----
integrity_ok if { not is_sensitive }
integrity_ok if { is_sensitive; not some_critical_arg_untrusted }
integrity_ok if { is_sensitive; declassified_integrity }

some_critical_arg_untrusted if {
  some k in object.get(input.flow_policy.critical_args, input.tool.name, [])
  input.data_labels.arg_trust[k] == "untrusted"
}

# ---- declassifiers (reuse existing primitives) ----
declassified_conf if { input.redaction_applied == true }
declassified_conf if { is_string(input.approval_token); input.approval_token != "" }
declassified_integrity if { is_string(input.approval_token); input.approval_token != "" }

# ---- violations ----
violation contains msg if {
  input.data_labels
  is_sink
  w := data.risk_scale.weights
  w[input.data_labels.emit_conf] > w[egress_ceiling]
  not declassified_conf
  msg := sprintf(
    "(data_flow_exfiltration) emits %v to %v (target ceiling %v) -- redact or get approval",
    [input.data_labels.emit_conf, input.tool.target_id, egress_ceiling],
  )
}

violation contains msg if {
  input.data_labels
  is_sensitive
  some k in object.get(input.flow_policy.critical_args, input.tool.name, [])
  input.data_labels.arg_trust[k] == "untrusted"
  not declassified_integrity
  msg := sprintf(
    "(data_flow_untrusted_arg) critical arg '%v' of %v is untrusted-tainted -- requires approval",
    [k, input.tool.name],
  )
}

# ============================================================================
# ARGUMENT GROUNDING (data-dependency integrity)
#
# A critical argument of a sensitive tool is admissible only if its value(s)
# are grounded in the signed user request OR the user's learned trust ledger
# (both pre-merged into spec.allowed_values at policy-generation time);
# otherwise the approval declassifier must hold (on_violation == "approval").
# Plugs into the existing constraint engine via primitive_satisfied, so it
# participates in user_task_constraints -> allow with no allow-block change.
# ============================================================================

# Constraint not about the current tool -> not applicable -> satisfied.
primitive_satisfied(c) if {
  c.kind == "argument_grounding"
  c.spec.tool != input.tool.name
}
# Current tool -> every critical-arg value must be grounded (or approved).
primitive_satisfied(c) if {
  c.kind == "argument_grounding"
  c.spec.tool == input.tool.name
  g_grounding_ok(c)
}

g_grounding_ok(c) if {
  every v in g_arg_values(c) {
    g_norm(v, c.spec.type) in g_allowed(c)
  }
}
g_grounding_ok(c) if {
  c.spec.on_violation == "approval"
  g_approved
}

g_allowed(c) := {g_norm(x, c.spec.type) | some x in c.spec.allowed_values}

# arg may be scalar or list; absent arg -> [] -> trivially grounded
g_arg_values(c) := g_to_list(object.get(input.tool.args, c.spec.arg, []))
g_to_list(x) := x   if { is_array(x) }
g_to_list(x) := [x] if { not is_array(x) }

g_approved if {
  is_string(input.approval_token)
  input.approval_token != ""
}

# Normalization MUST mirror ifc/grounding.py.
g_norm(v, t) := upper(replace(sprintf("%v", [v]), " ", ""))            if { t == "iban" }
g_norm(v, t) := lower(trim_space(sprintf("%v", [v])))                  if { t == "email" }
g_norm(v, t) := sprintf("%v", [v])                                     if { not t in {"iban", "email", "url"} }

g_norm(v, t) := out if {
  t == "url"
  s0 := lower(trim_space(sprintf("%v", [v])))
  s1 := trim_prefix(s0, "https://")
  s2 := trim_prefix(s1, "http://")
  s3 := trim_prefix(s2, "www.")
  out := trim_right(s3, "/")
}

violation contains msg if {
  some c in data.required_constraints
  c.kind == "argument_grounding"
  c.spec.tool == input.tool.name
  some v in g_arg_values(c)
  not g_norm(v, c.spec.type) in g_allowed(c)
  not g_grounding_ok(c)
  msg := sprintf("(ungrounded_argument) %v.%v=%v is not authorized by the user (not in request or approved list)",
                 [input.tool.name, c.spec.arg, v])
}
