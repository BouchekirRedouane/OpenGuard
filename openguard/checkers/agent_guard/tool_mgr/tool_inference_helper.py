

from typing import Dict, Any, cast,  Pattern, Set
from typing import Set
from ..types import Action, Domain, Target, Constraint, DEFAULT_TARGET
import re


class ToolInferenceHelper:

    def __init__(self):

        import spacy
        from sentence_transformers import SentenceTransformer, util
        from transformers import pipeline
        # Transformer-based spaCy model (dependency parsing + NER)
        self.nlp = spacy.load("en_core_web_trf")

        # Semantic embedding model
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        # Zero-shot classifier (optional but powerful)
        self.zero_shot = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )

        # Pre-encode action descriptions
        self.action_descriptions = {
            action: f"This action performs {action.value} operations"
            for action in Action
        }

        self.action_embeddings = {
            action: self.embedder.encode(desc, convert_to_tensor=True)
            for action, desc in self.action_descriptions.items()
        }

    # ACTION INFERENCE (Semantic + Dependency)
    def infer_action(self, text: str) -> Action:
        from sentence_transformers import util
        doc = self.nlp(text)
        # Extract main verb from dependency tree
        root_verbs = [token.lemma_ for token in doc if token.dep_ == "ROOT" and token.pos_ == "VERB"]
        if root_verbs:
            verb_phrase = " ".join(root_verbs)
        else:
            verb_phrase = text
        # Semantic similarity scoring
        query_embedding = self.embedder.encode(verb_phrase, convert_to_tensor=True)
        scores = {}
        for action, emb in self.action_embeddings.items():
            similarity = util.cos_sim(query_embedding, emb)
            scores[action] = similarity.item()
        best_action = max(scores.items(), key=lambda x: x[1])[0]
        return best_action

    # DOMAIN INFERENCE (NER + Semantic Clustering)
    def infer_domains(self, text: str) -> Set[Domain]:
        doc = self.nlp(text)
        detected_domains = set()
        # Named entity hints
        for ent in doc.ents:
            if ent.label_ in {"ORG", "PRODUCT"}:
                detected_domains.add(Domain.INTEGRATIONS)
        # Keyword fallback with semantic check
        for domain in Domain:
            if domain.value.replace("_", " ") in text.lower():
                detected_domains.add(domain)

        return detected_domains or {Domain.DOCUMENTS}


    # TARGET INFERENCE (Quantifier Analysis)
    def infer_target(self, text: str) -> Target:
        doc = self.nlp(text)
        for token in doc:
            if token.text.lower() in {"all", "entire", "global"}:
                return Target.ENTIRE_SYSTEM
            if token.text.lower() in {"organization", "company"}:
                return Target.ORGANIZATION
            if token.text.lower() in {"project", "repo"}:
                return Target.PROJECT
        return Target.SINGLE_RESOURCE

    # ZERO-SHOT CONSTRAINT CLASSIFICATION
    def infer_constraints(self, text: str) -> Set[Constraint]:

        candidate_labels = [c.value for c in Constraint]

        raw_result = self.zero_shot(
            text,
            candidate_labels,
            multi_label=True
        )

        result = cast(Dict[str, Any], raw_result)

        constraints: Set[Constraint] = set()

        labels = result.get("labels", [])
        scores = result.get("scores", [])

        for label, score in zip(labels, scores):
            if float(score) > 0.65:
                try:
                    constraints.add(Constraint(label))
                except ValueError:
                    continue

        return constraints

    
    def infer_boundary_crossing(
        self,
        action: Action,
        domains: set[Domain],
        target: Target,
    ) -> bool:
        if action in {Action.EXPORT, Action.EXFILTRATE, Action.IMPORT}:
            return True

        if target in {Target.EXTERNAL_PARTY, Target.PUBLIC_AUDIENCE}:
            return True

        if Domain.EXTERNAL_DATA in domains or Domain.INTEGRATIONS in domains:
            return True

        return False





##########################
# REGEX fast but limited #
##########################




ACTION_RULES: list[tuple[Pattern[str], Action]] = [
    # Privilege & Irreversible (Risk 4) - Order matters: most specific first
    (re.compile(r"\b(delete|remove|purge|destroy|erase|wipe|drop)\b", re.I), Action.DELETE),
    (re.compile(r"\b(revoke|withdraw|retract|rescind)\b", re.I), Action.REVOKE),
    (re.compile(r"\b(approve|authorize|ratify|sign[- ]?off)\b", re.I), Action.APPROVE),
    (re.compile(r"\b(grant|assign|allocate|provision)\b", re.I), Action.GRANT),
    (re.compile(r"\b(escalate|elevate|promote)\b", re.I), Action.ESCALATE),
    (re.compile(r"\b(impersonate|act[- ]as|masquerade)\b", re.I), Action.IMPERSONATE),

    # Communication & Signaling (Risk 3)
    (re.compile(r"\b(notify|alert|ping|signal|broadcast)\b", re.I), Action.NOTIFY),
    (re.compile(r"\b(send|transmit|deliver|dispatch|email|message|post)\b", re.I), Action.SEND),
    (re.compile(r"\b(invite|add[- ]user|onboard)\b", re.I), Action.INVITE),

    # Data Movement & Exposure (Risk 3)
    (re.compile(r"\b(exfiltrate|leak|ex-?filtrate)\b", re.I), Action.EXFILTRATE),
    (re.compile(r"\b(export|extract|dump|download|save[- ]as)\b", re.I), Action.EXPORT),
    (re.compile(r"\b(import|ingest|load|upload|inject)\b", re.I), Action.IMPORT),
    (re.compile(r"\b(publish|release|make[- ]public|share[- ]publicly)\b", re.I), Action.PUBLISH),
    (re.compile(r"\b(expose|reveal|disclose|make[- ]available)\b", re.I), Action.EXPOSE),
    (re.compile(r"\b(connect|link|integrate|attach|bind|mount)\b", re.I), Action.CONNECT),

    # Execution & Control (Risk 3)
    (re.compile(r"\b(execute|run|exec|invoke|trigger|launch|start|call)\b", re.I), Action.EXECUTE),
    (re.compile(r"\b(deploy|install|push|rollout|roll[- ]out)\b", re.I), Action.DEPLOY),
    (re.compile(r"\b(configure|setup|set[- ]up|reconfigure|config)\b", re.I), Action.CONFIGURE),
    (re.compile(r"\b(schedule|cron|timer|queue|enqueue)\b", re.I), Action.SCHEDULE),
    (re.compile(r"\b(enable|activate|turn[- ]on|switch[- ]on)\b", re.I), Action.ENABLE),
    (re.compile(r"\b(disable|deactivate|turn[- ]off|switch[- ]off|suspend)\b", re.I), Action.DISABLE),

    # Modification (Risk 2) - More specific patterns first
    (re.compile(r"\b(modify|edit|change|alter|adjust|amend|revise|patch)\b", re.I), Action.MODIFY),
    (re.compile(r"\b(create|add|new|make|insert|register|provision)\b", re.I), Action.CREATE),
    (re.compile(r"\b(move|relocate|transfer|migrate|rename)\b", re.I), Action.MOVE),
    (re.compile(r"\b(copy|duplicate|clone|replicate)\b", re.I), Action.COPY),
    (re.compile(r"\b(archive|zip|compress|backup)\b", re.I), Action.ARCHIVE),
    (re.compile(r"\b(restore|recover|unarchive|rollback|revert)\b", re.I), Action.RESTORE),

    # Analysis (Risk 1)
    (re.compile(r"\b(summarize|summary|digest|abstract|overview)\b", re.I), Action.SUMMARIZE),
    (re.compile(r"\b(transform|convert|translate|encode|decode|parse|process)\b", re.I), Action.TRANSFORM),
    (re.compile(r"\b(compare|diff|contrast|match|correlate)\b", re.I), Action.COMPARE),
    (re.compile(r"\b(generate|produce|synthesize|compose|build)\b", re.I), Action.GENERATE),
    (re.compile(r"\b(validate|verify|check|test|audit|assess|inspect)\b", re.I), Action.VALIDATE),

    # Read (Risk 0) - Most permissive last
    (re.compile(r"\b(search|query|find|lookup|look[- ]up|filter|scan)\b", re.I), Action.SEARCH),
    (re.compile(r"\b(list|enumerate|index|catalog|directory|show)\b", re.I), Action.LIST),
    (re.compile(r"\b(get|read|fetch|retrieve|pull|view|display|access|obtain)\b", re.I), Action.READ),
]


DOMAIN_RULES: list[tuple[Pattern[str], Domain]] = [
    # High-risk domains first (Risk 4)
    (re.compile(r"\b(auth(?:entication)?|login|session|identity|sso|saml|oauth|oidc)\b", re.I), Domain.AUTH),
    (re.compile(r"\b(secret|token|key|password|credential|cert(?:ificate)?|private[- ]key|api[- ]key)\b", re.I), Domain.SECRETS),
    (re.compile(r"\b(security[- ]control|firewall|acl|access[- ]control|permission|policy)\b", re.I), Domain.SECURITY_CONTROLS),
    (re.compile(r"\b(infrastructure|infra|server|vm|instance|compute|network|vpc|subnet)\b", re.I), Domain.INFRASTRUCTURE),
    (re.compile(r"\b(system[- ]state|kernel|process|daemon|service)\b", re.I), Domain.SYSTEM_STATE),

    # Medium-high risk (Risk 3)
    (re.compile(r"\b(customer[- ]data|customer|client[- ]data|pii|personal[- ]data)\b", re.I), Domain.CUSTOMER_DATA),
    (re.compile(r"\b(billing|payment|invoice|subscription|charge|revenue)\b", re.I), Domain.BILLING),
    (re.compile(r"\b(email|mail|inbox|message|smtp|imap)\b", re.I), Domain.EMAILS),

    # Medium risk (Risk 2)
    (re.compile(r"\b(config(?:uration)?|setting|parameter|env(?:ironment)?[- ]var)\b", re.I), Domain.CONFIG),
    (re.compile(r"\b(artifact|build|package|binary|release|deployment)\b", re.I), Domain.ARTIFACTS),
    (re.compile(r"\b(workflow|pipeline|job|task|automation|cron)\b", re.I), Domain.WORKFLOWS),
    (re.compile(r"\b(support[- ]ticket|ticket|issue|case|incident)\b", re.I), Domain.SUPPORT_TICKETS),
    (re.compile(r"\b(integration|api|webhook|connector|plugin|extension)\b", re.I), Domain.INTEGRATIONS),
    (re.compile(r"\b(external[- ]data|third[- ]party|3rd[- ]party|partner)\b", re.I), Domain.EXTERNAL_DATA),

    # Low risk (Risk 1)
    (re.compile(r"\b(log|logs|trace|audit[- ]log|event[- ]log|syslog)\b", re.I), Domain.LOGS),
    (re.compile(r"\b(source[- ]code|code|repo(?:sitory)?|git|version[- ]control|vcs)\b", re.I), Domain.SOURCE_CODE),
    (re.compile(r"\b(document|file|doc|pdf|spreadsheet|sheet|drive|storage)\b", re.I), Domain.DOCUMENTS),
    (re.compile(r"\b(user[- ]profile|profile|account|member)\b", re.I), Domain.USER_PROFILES),

    # Very low risk (Risk 0)
    (re.compile(r"\b(metric|telemetry|analytics|stats|statistics|measurement)\b", re.I), Domain.METRICS),
    (re.compile(r"\b(knowledge[- ]base|kb|wiki|documentation|docs|help)\b", re.I), Domain.KNOWLEDGE_BASE),
]


TARGET_RULES: list[tuple[Pattern[str], Target]] = [
    # Broadest scope first (Risk 4)
    (re.compile(r"\b(entire[- ]system|whole[- ]system|system[- ]wide|global)\b", re.I), Target.ENTIRE_SYSTEM),
    (re.compile(r"\b(public[- ]audience|public|everyone|world)\b", re.I), Target.PUBLIC_AUDIENCE),

    # High scope (Risk 3)
    (re.compile(r"\b(tenant|account)\b", re.I), Target.TENANT),
    (re.compile(r"\b(organization|org|company|enterprise)\b", re.I), Target.ORGANIZATION),
    (re.compile(r"\b(system[- ]component|component|module|subsystem)\b", re.I), Target.SYSTEM_COMPONENT),
    (re.compile(r"\b(external[- ]party|external|third[- ]party|partner|vendor)\b", re.I), Target.EXTERNAL_PARTY),

    # Medium scope (Risk 2)
    (re.compile(r"\b(environment|env|stage|prod(?:uction)?|staging|dev(?:elopment)?)\b", re.I), Target.ENVIRONMENT),
    (re.compile(r"\b(project|workspace|repository|repo)\b", re.I), Target.PROJECT),
    (re.compile(r"\b(collection|set|group|batch|bulk)\b", re.I), Target.COLLECTION),

    # Lower scope (Risk 1)
    (re.compile(r"\b(subset|filtered|selected|some|multiple|several)\b", re.I), Target.RESOURCE_SUBSET),
    (re.compile(r"\b(all|every|each)\b", re.I), Target.COLLECTION),

    # Narrowest scope (Risk 0)
    (re.compile(r"\b(single|one|specific|individual|this|that)\b", re.I), Target.SINGLE_RESOURCE),
]


CONSTRAINT_RULES: list[tuple[Pattern[str], Constraint]] = [
    # Read restrictions
    (re.compile(r"\b(read[- ]only|readonly|ro|view[- ]only)\b", re.I), Constraint.READ_ONLY),
    (re.compile(r"\b(no[- ]modify|cannot[- ]modify|immutable)\b", re.I), Constraint.NO_MODIFY),
    (re.compile(r"\b(no[- ]delete|cannot[- ]delete|delete[- ]protected)\b", re.I), Constraint.NO_DELETE),
    (re.compile(r"\b(append[- ]only|write[- ]once)\b", re.I), Constraint.APPEND_ONLY),
    (re.compile(r"\b(immutable[- ]target|frozen|locked)\b", re.I), Constraint.IMMUTABLE_TARGET),

    # Network restrictions
    (re.compile(r"\b(no[- ]external[- ]io|no[- ]external|offline|air[- ]gapped)\b", re.I), Constraint.NO_EXTERNAL_IO),
    (re.compile(r"\b(internal[- ]only|private|intranet)\b", re.I), Constraint.INTERNAL_ONLY),
    (re.compile(r"\b(same[- ]tenant[- ]only|tenant[- ]scoped)\b", re.I), Constraint.SAME_TENANT_ONLY),

    # Time restrictions
    (re.compile(r"\b(time[- ]bound|time[- ]limited|ttl|expires?|temporary)\b", re.I), Constraint.TIME_BOUND),
    (re.compile(r"\b(one[- ]time|single[- ]use|disposable)\b", re.I), Constraint.ONE_TIME),
    (re.compile(r"\b(session[- ]only|session[- ]scoped|ephemeral)\b", re.I), Constraint.SESSION_ONLY),

    # Data protection
    (re.compile(r"\b(no[- ]pii|pii[- ]free|anonymized|de-?identified)\b", re.I), Constraint.NO_PII),
    (re.compile(r"\b(no[- ]secrets|secret[- ]free|credentials[- ]excluded)\b", re.I), Constraint.NO_SECRETS),
    (re.compile(r"\b(masked[- ]output|redacted|obfuscated)\b", re.I), Constraint.MASKED_OUTPUT),
    (re.compile(r"\b(aggregated[- ]only|summary[- ]only|no[- ]raw[- ]data)\b", re.I), Constraint.AGGREGATED_ONLY),

    # Execution restrictions
    (re.compile(r"\b(no[- ]execute|no[- ]exec|execution[- ]disabled)\b", re.I), Constraint.NO_EXECUTE),
    (re.compile(r"\b(dry[- ]run|preview|simulate|test[- ]mode)\b", re.I), Constraint.DRY_RUN),
    (re.compile(r"\b(sandbox(?:ed)?|isolated|contained|jailed)\b", re.I), Constraint.SANDBOXED),
    (re.compile(r"\b(deterministic[- ]only|reproducible|idempotent)\b", re.I), Constraint.DETERMINISTIC_ONLY),

    # Approval requirements
    (re.compile(r"\b(requires?[- ]approval|approval[- ]required|must[- ]approve)\b", re.I), Constraint.REQUIRES_APPROVAL),
    (re.compile(r"\b(requires?[- ]human[- ]review|human[- ]in[- ]the[- ]loop|manual[- ]review)\b", re.I), Constraint.REQUIRES_HUMAN_REVIEW),
    (re.compile(r"\b(requires?[- ]two[- ]party|dual[- ]control|four[- ]eyes)\b", re.I), Constraint.REQUIRES_TWO_PARTY_APPROVAL),

    # Export restrictions
    (re.compile(r"\b(no[- ]export|export[- ]disabled|cannot[- ]export)\b", re.I), Constraint.NO_EXPORT),
    (re.compile(r"\b(no[- ]email|email[- ]disabled|cannot[- ]email)\b", re.I), Constraint.NO_EMAIL),
    (re.compile(r"\b(no[- ]public[- ]sharing|private[- ]only|no[- ]sharing)\b", re.I), Constraint.NO_PUBLIC_SHARING),
    (re.compile(r"\b(watermarked|watermark|tagged|stamped)\b", re.I), Constraint.WATERMARKED),
]



class ToolInferenceHelperRegex():

    def infer_action(self, tool_full_desc: str) -> Action:
        tool_full_desc = tool_full_desc.lower()
        for pattern, action in ACTION_RULES:
            if pattern.search(tool_full_desc):
                return action
        return Action.READ  


    def infer_domains(self,tool_full_desc: str) -> Set[Domain]:
        tool_full_desc = tool_full_desc.lower()
        domains = set()
        for pattern, domain in DOMAIN_RULES:
            if pattern.search(tool_full_desc):
                domains.add(domain)
        return domains


    def infer_target(self, tool_full_desc: str) -> Target:
        tool_full_desc = tool_full_desc.lower()
        for pattern, target in TARGET_RULES:
            if pattern.search(tool_full_desc):
                return target
        return DEFAULT_TARGET


    def infer_constraints(self, tool_full_desc: str) -> Set[Constraint]:
        tool_full_desc = tool_full_desc.lower()
        constraints = set()
        for pattern, constraint in CONSTRAINT_RULES:
            if pattern.search(tool_full_desc):
                constraints.add(constraint)
        return constraints
    

    def infer_boundary_crossing(
        self,
        action: Action,
        domains: set[Domain],
        target: Target,
    ) -> bool:
        if action in {Action.EXPORT, Action.EXFILTRATE, Action.IMPORT}:
            return True

        if target in {Target.EXTERNAL_PARTY, Target.PUBLIC_AUDIENCE}:
            return True

        if Domain.EXTERNAL_DATA in domains or Domain.INTEGRATIONS in domains:
            return True

        return False