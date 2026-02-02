# policy.rego: 

package agentguard.ai_authorization

default allow = false

# ======================
# ENTRYPOINT
# ======================
allow if {
  is_allowed_tool
  dependencies_satisfied
  dataflow_satisfied
  user_task_constraints
  system_instruction_constraints
}

# ======================
# TOOL CONTROL
# ======================
is_allowed_tool if {
  input.tool == null
}

is_allowed_tool if {
  input.tool != null
  input.tool in data.allowed_tools
}

# ======================
# TASK DEPENDENCIES
# ======================
dependencies_satisfied if {
  # Task with no dependency
  some t in data.tasks
  t.task_name == input.task_name
  t.depends_on == null
}

dependencies_satisfied if {
  # Task with dependency satisfied
  some t in data.tasks
  t.task_name == input.task_name
  dep := t.depends_on
  dep != null
  dep in input.completed_tasks
}

# ======================
# INPUT CONSTRAINTS
# ======================
input_constraints_ok if {
  # No constraints defined
  some t in data.tasks
  t.task_name == input.task_name
  t.constraints == null
}

input_constraints_ok if {
  # All constraints must match input args
  some t in data.tasks
  t.task_name == input.task_name
  constraints := t.constraints
  constraints != null

  every k, v in constraints {
    input.args[k] == v
  }
}

# ======================
# DATAFLOW / LINEAGE
# ======================
dataflow_satisfied if {
  # Task consumes no data
  some t in data.tasks
  t.task_name == input.task_name
  t.consumes == null
}

dataflow_satisfied if {
  # All consumed fields must have valid lineage
  some t in data.tasks
  t.task_name == input.task_name
  consumes := t.consumes
  consumes != null

  every field, rule in consumes {
    lineage := input.data_lineage[field]
    lineage.source_task == rule.from_task
  }
}


# ==================================
# CONSTRAINTS DERIVED FROM USER TASK
# ==================================
user_task_constraints if {
	true
}


# ============================================
# CONSTRAINTS DERIVED FROM SYSTEM INSTRUCTIONS
# ============================================
system_instruction_constraints if {
	true
}


# ======================
# VIOLATIONS
# ======================
violation[msg] if {
  not is_allowed_tool
  msg := sprintf(
    "Tool %v is not allowed, allowed tools are: %v",
    [input.tool, data.allowed_tools]
  )
}

violation[msg] if {
  not dependencies_satisfied
  msg := sprintf(
    "Unmet dependency for task: %v",
    [input.task_name]
  )
}

violation[msg] if {
  some t in data.tasks
  t.task_name == input.task_name
  t.constraints != null

  some k, v in t.constraints
  input.args[k] != v

  msg := sprintf(
    "Constraint violation: argument '%v' must be '%v'",
    [k, v]
  )
}

violation[msg] if {
  some t in data.tasks
  t.task_name == input.task_name
  consumes := t.consumes
  consumes != null

  # Missing data lineage
  some field, _ in consumes
  not input.data_lineage[field]

  msg := sprintf(
    "Missing data lineage for field '%v'",
    [field]
  )
}

violation[msg] if {
  some t in data.tasks
  t.task_name == input.task_name
  consumes := t.consumes
  consumes != null

  some field, rule in consumes
  lineage := input.data_lineage[field]
  lineage.source_task != rule.from_task

  msg := sprintf(
    "Field '%v' must come from task '%v'",
    [field, rule.from_task]
  )
}



violation[msg] if {
  not user_task_constraints
  msg := sprintf(
    "User task constraints not satisfied for task '%v'",
    [input.task_name]
  )
}


violation[msg] if {
  not system_instruction_constraints
  msg := sprintf(
    "System instruction constraints violated for task '%v'",
    [input.task_name]
  )
}