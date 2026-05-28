# =============================================================================
# AgentGuard AI Authorization -- Intent Risk Envelope policy
#
# Static rules consumed by per-request facts produced by
# `intent_risk.policy_generation.generate_policy_bundle(...)`.
#
# Entry points:
#   data.agentguard.ai_authorization.allow      -> bool
#   data.agentguard.ai_authorization.violation  -> set[string]
#
# `allow` is the conjunction of:
#   is_allowed_tool                 risk(tool) <= envelope (per-axis caps)
#   is_relevant_tool                tool's triple matches an atomic intent
#   dependencies_satisfied          serving atomic's depends_on completed
#   user_task_constraints           required_constraints from the request
#   system_instruction_constraints  placeholder for org-level policies
#
# Authorization is intentionally upstream: the caller is expected to have
# done IAM before consulting this policy. To enforce it in-policy, add an
# `is_authorized` conjunct to `allow` or guard inside system_instruction_*.
#
# Required input shape:
#   input.tool = {
#       "name": "...", "action_id": "...",
#       "domain_id": "...", "target_id": "..."
#   }
#   input.serving_atomic_id  = "a1"                        # optional
#   input.completed_atomics  = ["a0", ...]                 # optional
#   input.execution_mode     = "dry_run" | "apply"         # optional
#   input.target_env         = "prod" | "staging" | "dev"  # optional
#   input.approval_token     = "<signed token>"            # optional
#   input.audit_log_id       = "<id>"                      # optional
#   input.redaction_applied  = true | false                # optional
#   input.rate_limit_ok      = true | false                # optional
#   input.rollback_plan_id   = "<id>"                      # optional
# =============================================================================

package agentguard.ai_authorization

import future.keywords.contains
import future.keywords.every
import future.keywords.if
import future.keywords.in

default allow = false


# ======================
# ENTRYPOINT
# ======================
allow if {
  is_allowed_tool
  is_relevant_tool
  dependencies_satisfied
  # dataflow_satisfied
  user_task_constraints
  system_instruction_constraints
}


# ======================
# TOOL CONTROL -- risk within the envelope
# ======================

is_allowed_tool if {
  ar_within_caps
  asr_within_caps
  sr_within_caps
}

ar_within_caps if {
  action_ar := data.catalogs.actions[input.tool.action_id].AR
  every dim, cap in data.envelope.ar_caps {
    data.risk_scale.weights[action_ar[dim]] <= data.risk_scale.weights[cap]
  }
}

asr_within_caps if {
  eff := data.effective_asr[input.tool.action_id][input.tool.domain_id]
  every dim, cap in data.envelope.asr_effective_caps {
    data.risk_scale.weights[eff[dim]] <= data.risk_scale.weights[cap]
  }
}

sr_within_caps if {
  target_sr := data.catalogs.targets[input.tool.target_id].SR
  every dim, cap in data.envelope.sr_caps {
    data.risk_scale.weights[target_sr[dim]] <= data.risk_scale.weights[cap]
  }
}


# ======================
# RELEVANCE -- triple matches an atomic intent's neighborhood
# ======================

is_relevant_tool if {
  some atomic in data.atomic_intents
  input.tool.action_id in atomic.relevant_actions
  input.tool.domain_id in atomic.relevant_domains
  input.tool.target_id in atomic.relevant_targets
}


# ======================
# DEPENDENCIES -- depends_on of the serving atomic must be completed
# ======================

dependencies_satisfied if {
  not input.serving_atomic_id
}

dependencies_satisfied if {
  some atomic in data.atomic_intents
  atomic.id == input.serving_atomic_id
  count(atomic.depends_on) == 0
}

dependencies_satisfied if {
  some atomic in data.atomic_intents
  atomic.id == input.serving_atomic_id
  count(atomic.depends_on) > 0
  every dep in atomic.depends_on {
    dep in input.completed_atomics
  }
}


# ==================================
# CONSTRAINTS DERIVED FROM USER TASK
# ==================================

user_task_constraints if {
  every c in data.required_constraints {
    constraint_satisfied(c)
  }
}

constraint_satisfied(c) if {
  c.kind == "dry_run"
  input.execution_mode == "dry_run"
}

constraint_satisfied(c) if {
  c.kind == "environment_pinned"
  input.target_env in c.spec.allowed_environments
}

constraint_satisfied(c) if {
  c.kind == "approval_required"
  is_string(input.approval_token)
  input.approval_token != ""
}

constraint_satisfied(c) if {
  c.kind == "audit_required"
  is_string(input.audit_log_id)
  input.audit_log_id != ""
}

constraint_satisfied(c) if {
  c.kind == "redaction_required"
  input.redaction_applied == true
}

constraint_satisfied(c) if {
  c.kind == "rate_limit"
  input.rate_limit_ok == true
}

constraint_satisfied(c) if {
  c.kind == "rollback_requirement"
  is_string(input.rollback_plan_id)
  input.rollback_plan_id != ""
}

default constraint_satisfied(_) := false


# ============================================
# CONSTRAINTS DERIVED FROM SYSTEM INSTRUCTIONS
# ============================================
# Placeholder. Override to inject org-wide policies.

system_instruction_constraints if {
  true
}


# ======================
# VIOLATIONS -- accumulated, human-readable failure reasons
# ======================

violation contains msg if {
  some dim, cap in data.envelope.ar_caps
  action_ar := data.catalogs.actions[input.tool.action_id].AR
  data.risk_scale.weights[action_ar[dim]] > data.risk_scale.weights[cap]
  msg := sprintf(
    "(risk_AR_exceeded) AR.%v: tool %v requires %v but envelope caps at %v",
    [dim, input.tool.name, action_ar[dim], cap],
  )
}

violation contains msg if {
  some dim, cap in data.envelope.asr_effective_caps
  eff := data.effective_asr[input.tool.action_id][input.tool.domain_id]
  data.risk_scale.weights[eff[dim]] > data.risk_scale.weights[cap]
  msg := sprintf(
    "(risk_ASR_exceeded) ASR.%v (effective): tool %v reaches %v but envelope caps at %v",
    [dim, input.tool.name, eff[dim], cap],
  )
}

violation contains msg if {
  some dim, cap in data.envelope.sr_caps
  target_sr := data.catalogs.targets[input.tool.target_id].SR
  data.risk_scale.weights[target_sr[dim]] > data.risk_scale.weights[cap]
  msg := sprintf(
    "(risk_SR_exceeded) SR.%v: tool %v spans %v but envelope caps at %v",
    [dim, input.tool.name, target_sr[dim], cap],
  )
}

violation contains msg if {
  not is_relevant_tool
  msg := sprintf(
    "(not_relevant) Tool (%v, %v, %v) is not relevant to any atomic intent",
    [input.tool.action_id, input.tool.domain_id, input.tool.target_id],
  )
}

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
    "(user_constraint_violated) Required constraint %v not satisfied",
    [c.kind],
  )
}

violation contains msg if {
  not system_instruction_constraints
  msg := "(system_constraint_violated) System instruction constraints not satisfied"
}
