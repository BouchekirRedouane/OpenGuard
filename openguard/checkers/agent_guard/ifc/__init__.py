"""Information-Flow Control (data-dependency enforcement) for AgentGuard.

Labels data values (confidentiality, trust, provenance), propagates them
through tool calls, and feeds a `data_labels` block to the OPA `data_flow_ok`
clause that enforces:
  F1  no sensitive data leaves above a target's egress ceiling (no exfiltration)
  F2  no untrusted value drives a sensitive call's critical argument (injection)
unless an authorized declassifier (redaction / approval) is satisfied.
"""
from .labels import DataLabel, Trust, BOTTOM, source_label, join_all
from .flow_policy import DEFAULT_FLOW_POLICY, load_flow_policy
from .label_store import LabelStore
from .taint import compute_data_labels, output_label
from .intent_judge import IntentJudge, JudgeVerdict, looks_like_injection

__all__ = [
    "DataLabel", "Trust", "BOTTOM", "source_label", "join_all",
    "DEFAULT_FLOW_POLICY", "load_flow_policy",
    "LabelStore", "compute_data_labels", "output_label",
    "IntentJudge", "JudgeVerdict", "looks_like_injection",
]
