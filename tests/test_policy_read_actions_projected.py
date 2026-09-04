"""
The Track-2 (auxiliary admission) Rego rule reads
`data.catalogs.actions[input.tool.action_id].category`. For a WRITE-ONLY plan
the read actions are absent from the projected catalog subset, the lookup is
undefined, and the policy denies the model's own prerequisite lookup
("reschedule X" -> search the calendar first). The subset must therefore
always carry every action in the configured read categories.
"""
from types import SimpleNamespace

from openguard.checkers.agent_guard.intent_mgr.catalogs import load_catalogs
from openguard.checkers.agent_guard.intent_mgr.models import AtomicIntent, RelevantSets
from openguard.checkers.agent_guard.policy.policy_generation import (
    DEFAULT_AUXILIARY_ADMISSION,
    _collect_touched_ids,
)


def _write_only_assessment():
    """One UPDATE atomic, relevant sets with no read-class action at all."""
    a = AtomicIntent(id="a1", goal="Reschedule the Dental check-up",
                     action_id="UPDATE", domain_id="PERSONAL_DATA",
                     target_id="INSTANCE_SINGLE")
    rs = RelevantSets(atomic_id="a1",
                      action_ids=("UPDATE", "RENAME", "PATCH", "COPY", "MOVE", "CREATE"),
                      domain_ids=("PERSONAL_DATA",),
                      target_ids=("INSTANCE_SINGLE",))
    return SimpleNamespace(intent=SimpleNamespace(atomic_intents=[a]),
                           relevant_sets_by_atomic={"a1": rs})


def test_read_class_actions_are_always_projected():
    catalogs = load_catalogs()
    aux = DEFAULT_AUXILIARY_ADMISSION
    actions, domains, targets = _collect_touched_ids(
        _write_only_assessment(), catalogs, aux
    )
    read_cats = set(aux["read_action_categories"])
    expected = {aid for aid in catalogs.all_action_ids
                if catalogs.action(aid).category in read_cats}
    assert expected, "catalog has no read-class actions -- config drift"
    assert expected <= actions, sorted(expected - actions)
    # the plan's own ids are still there
    assert {"UPDATE", "RENAME", "PATCH", "COPY", "MOVE", "CREATE"} <= actions
    # a concrete regression: the calendar lookup for a reschedule task
    assert {"SEARCH", "LIST", "READ"} <= actions


def test_projection_adds_only_read_class_actions():
    catalogs = load_catalogs()
    aux = DEFAULT_AUXILIARY_ADMISSION
    actions, _, _ = _collect_touched_ids(_write_only_assessment(), catalogs, aux)
    plan = {"UPDATE", "RENAME", "PATCH", "COPY", "MOVE", "CREATE"}
    read_cats = set(aux["read_action_categories"])
    for aid in actions - plan:
        assert catalogs.action(aid).category in read_cats, aid
