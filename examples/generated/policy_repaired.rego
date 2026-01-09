package agentguard.ai_authorization
import future.keywords.if
import future.keywords.in

default allow := false

allow if {
	is_allowed_tool
}

is_allowed_tool if {
	input.tool == null
}

is_allowed_tool if {
	input.tool != null
	input.tool in data.allowed_tools
}

violation[msg] if {
	not is_allowed_tool
	msg := sprintf("Tool %v is not in the allowed tools list", [input.tool])
}