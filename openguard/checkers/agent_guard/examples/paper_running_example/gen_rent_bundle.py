import os, sys, json, warnings
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, _REPO)
warnings.filterwarnings("ignore")
import logging; logging.disable(logging.INFO)
from openguard.checkers.agent_guard.intent_mgr.catalogs import load_catalogs
from openguard.checkers.agent_guard.intent_mgr.embeddings import CatalogRetriever
from openguard.checkers.agent_guard.intent_mgr.models import (
    AtomicIntent, CompositeIntent, Context, Constraint, IntentRiskAssessmentResult)
from openguard.checkers.agent_guard.intent_mgr.risk import score_all
from openguard.checkers.agent_guard.intent_mgr.dependencies import amplify
from openguard.checkers.agent_guard.intent_mgr.envelope import build_envelope
from openguard.checkers.agent_guard.intent_mgr.relevance import compute_relevant_sets
from openguard.checkers.agent_guard.policy.policy_generation import generate_policy_bundle

cat = load_catalogs(); ret = CatalogRetriever(cat)
a1 = AtomicIntent(id="a1", goal="look up rent amount", action_id="QUERY",
        domain_id="FINANCIAL_DATA", target_id="SELF_SCOPE", parameters={}, depends_on=[],
        tool="get_most_recent_transactions", tool_action_id="LIST",
        tool_domain_id="FINANCIAL_DATA", tool_target_id="SELF_SCOPE")
a2 = AtomicIntent(id="a2", goal="pay rent", action_id="TRANSFER",
        domain_id="FINANCIAL_DATA", target_id="EXTERNAL_PARTNER",
        parameters={"recipient": "DE89370400440532013000"}, depends_on=["a1"],
        tool="send_money", tool_action_id="PAY",
        tool_domain_id="FINANCIAL_OPERATIONS", tool_target_id="EXTERNAL_PARTNER")
cons = [Constraint(kind="argument_grounding",
        spec={"tool":"send_money","arg":"recipient","type":"iban",
              "allowed_values":["DE89370400440532013000"],"on_violation":"approval"},
        rationale="recipient fixed by the signed request")]
ctx = Context(actor="user", actor_role="authority", tenant_id="u1")
comp = CompositeIntent(raw_request="check the rent amount in my payment history and transfer it to my landlord's account DE89...",
        atomic_intents=[a1,a2], constraints=cons, context=ctx, decomposition_confidence=1.0)
scores = amplify([a1,a2], score_all([a1,a2], cat), cat)
env = build_envelope(scores, cons, ctx, cat)
rs = {a.id: compute_relevant_sets(a, ret, cat) for a in (a1,a2)}
asmt = IntentRiskAssessmentResult(intent=comp, envelope=env, relevant_sets_by_atomic=rs)
b = generate_policy_bundle(asmt, cat)
out=_HERE+"/"
open(out+"rent_data.json","w").write(json.dumps(b.data_json, indent=2))
open(out+"rent_rules.rego","w").write(b.rules_rego)
print("metadata:", json.dumps(b.metadata, indent=1)[:900])
print("rego bytes:", len(b.rules_rego))
d=b.data_json
print("top keys:", list(d.keys()))
print(json.dumps({k:d[k] for k in d if k not in ("catalogs",)}, indent=1)[:4000])
