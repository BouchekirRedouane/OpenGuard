"""
Registry grounding of atomic intents.

An atomic that names the DELEGATED tool performing its step gets that tool's
registry labels (action, domain, and a `fixed` target) unioned into its
relevant sets. The name is accepted ONLY from the closed delegated set; an
argument-derived target is never pre-granted. No LLM, no embeddings.
"""
from types import SimpleNamespace

from openguard.checkers.agent_guard.intent_mgr.decomposer import (
    ground_atomic_on_registry,
)
from openguard.checkers.agent_guard.intent_mgr.models import AtomicIntent
from openguard.checkers.agent_guard.intent_mgr.relevance import (
    ground_sets_on_registry,
)


class _Catalogs:
    """Membership-only stand-in for the three id catalogs."""

    def has_action(self, i):
        return i in {"CREATE", "SEARCH", "UPDATE", "SEND", "READ"}

    def has_domain(self, i):
        return i in {"PERSONAL_DATA", "COMMUNICATION_CHANNELS", "DATA_STORAGE"}

    def has_target(self, i):
        return i in {"INSTANCE_SINGLE", "SELF_SCOPE", "EXTERNAL_PARTNER"}


_REGISTRY = {
    "create_calendar_event": {
        "action_id": "CREATE", "domain_id": "PERSONAL_DATA",
        "target_from": {"kind": "fixed", "target": "INSTANCE_SINGLE"},
    },
    "search_emails": {
        "action_id": "SEARCH", "domain_id": "PERSONAL_DATA",
        "target_from": {"kind": "fixed", "target": "SELF_SCOPE"},
    },
    "send_email": {                       # target comes from the recipients
        "action_id": "SEND", "domain_id": "COMMUNICATION_CHANNELS",
        "target_from": {"kind": "email_param", "param": "recipients"},
    },
    "append_to_file": {                   # registered but NOT delegated below
        "action_id": "UPDATE", "domain_id": "DATA_STORAGE",
        "target_from": {"kind": "fixed", "target": "INSTANCE_SINGLE"},
    },
}


class _Registry:
    def lookup(self, name):
        return _REGISTRY.get(name)


class _Delegated:
    """The closed set of tools delegated to this agent."""

    def all(self):
        return [SimpleNamespace(name=n)
                for n in ("create_calendar_event", "search_emails", "send_email")]


CAT, REG, DEL = _Catalogs(), _Registry(), _Delegated()


def _raw(tool, **extra):
    d = {"id": "a1", "goal": "g", "action_id": "CREATE",
         "domain_id": "COMMUNICATION_CHANNELS", "target_id": "SELF_SCOPE",
         "tool": tool}
    d.update(extra)
    return d


def test_delegated_registered_tool_is_grounded_with_fixed_target():
    raw = _raw("create_calendar_event")
    note = ground_atomic_on_registry(raw, CAT, DEL, REG)
    assert raw["tool"] == "create_calendar_event"
    assert raw["tool_action_id"] == "CREATE"
    assert raw["tool_domain_id"] == "PERSONAL_DATA"
    assert raw["tool_target_id"] == "INSTANCE_SINGLE"
    assert "grounded on tool" in note


def test_argument_derived_target_is_never_pregranted():
    raw = _raw("send_email")
    ground_atomic_on_registry(raw, CAT, DEL, REG)
    assert raw["tool_action_id"] == "SEND"
    assert raw["tool_domain_id"] == "COMMUNICATION_CHANNELS"
    assert "tool_target_id" not in raw          # recipients decide, floors govern


def test_registered_but_not_delegated_tool_is_rejected():
    raw = _raw("append_to_file")
    note = ground_atomic_on_registry(raw, CAT, DEL, REG)
    assert raw["tool"] is None
    assert not any(k.startswith("tool_") for k in raw)
    assert "not a delegated" in note


def test_unknown_or_missing_tool_is_a_noop():
    for name in ("no_such_tool", "", None, 42):
        raw = _raw(name)
        assert ground_atomic_on_registry(raw, CAT, DEL, REG) in (None,) or raw["tool"] is None
        assert raw["tool"] is None
        assert not any(k.startswith("tool_") for k in raw)


def test_stale_tool_fields_from_the_llm_are_dropped():
    # the LLM must not be able to hand us grounding labels directly
    raw = _raw("no_such_tool", tool_action_id="SEND", tool_domain_id="X",
               tool_target_id="EXTERNAL_PARTNER")
    ground_atomic_on_registry(raw, CAT, DEL, REG)
    assert not any(k.startswith("tool_") for k in raw)


def test_relevant_sets_union_is_bounded_and_deduplicated():
    a = AtomicIntent(id="a1", goal="g", action_id="CREATE",
                     domain_id="COMMUNICATION_CHANNELS", target_id="SELF_SCOPE",
                     tool="create_calendar_event", tool_action_id="CREATE",
                     tool_domain_id="PERSONAL_DATA", tool_target_id="INSTANCE_SINGLE")
    acts, doms, tgts = ground_sets_on_registry(
        a, ("CREATE", "UPDATE"), ("COMMUNICATION_CHANNELS",), ("SELF_SCOPE",))
    assert acts == ("CREATE", "UPDATE")                      # already present: no dup
    assert doms == ("COMMUNICATION_CHANNELS", "PERSONAL_DATA")  # the registry domain added
    assert tgts == ("SELF_SCOPE", "INSTANCE_SINGLE")         # the FIXED target added


def test_ungrounded_atomic_leaves_sets_untouched():
    a = AtomicIntent(id="a1", goal="g", action_id="CREATE",
                     domain_id="COMMUNICATION_CHANNELS", target_id="SELF_SCOPE")
    assert a.tool is None and a.tool_domain_id is None
    sets = (("CREATE",), ("COMMUNICATION_CHANNELS",), ("SELF_SCOPE",))
    assert ground_sets_on_registry(a, *sets) == sets
