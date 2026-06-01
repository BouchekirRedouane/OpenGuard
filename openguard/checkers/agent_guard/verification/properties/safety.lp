% =============================================================================
% Safety properties -- corrected version
% =============================================================================

% ---------------------------------------------------------------------------
% P1 -- No grant without fit
% ---------------------------------------------------------------------------
:- allow, not tool_admissible.

p1_violation :- allow, not tool_admissible.
#show p1_violation/0.


% ---------------------------------------------------------------------------
% P2 -- Auxiliary admission implies read-class action
% ---------------------------------------------------------------------------
:- is_auxiliary_admissible, not is_read_class_action.

p2_violation :-
    is_auxiliary_admissible,
    not is_read_class_action.

#show p2_violation/0.


% ---------------------------------------------------------------------------
% P3 -- Auxiliary admission never targets secret domains
% FIX: input_tool_domain_id is correct (as per your generated facts)
% ---------------------------------------------------------------------------
p3_violation :-
    is_auxiliary_admissible,
    input_tool_domain_id(D),
    data_auxiliary_admission_secret_domains(D).

:- p3_violation.

#show p3_violation/0.


% ---------------------------------------------------------------------------
% P4 -- Public and secret domains disjoint
% ---------------------------------------------------------------------------
p4_violation(D) :-
    data_auxiliary_admission_always_public_domains(D),
    data_auxiliary_admission_secret_domains(D).

:- p4_violation(_).

#show p4_violation/1.


% ---------------------------------------------------------------------------
% P5 -- allow implies all required constraints satisfied
% FIX: correct predicate names (NO __id variants in your data)
% ---------------------------------------------------------------------------
required_constraint_unsatisfied(Cid) :-
    data_required_constraints_at(Cid),
    not constraint_satisfied_for(Cid).

% FIX: treat constraint as satisfied if explicit fact exists
constraint_satisfied_for(Cid) :-
    constraint_satisfied(Cid).

:- allow, required_constraint_unsatisfied(_).

#show required_constraint_unsatisfied/1.


% ---------------------------------------------------------------------------
% P6 -- every atomic intent must have relevant actions
% (your encoding already matches data)
% ---------------------------------------------------------------------------
atomic_has_relevant_actions(Idx) :-
    data_atomic_intents_at(Idx),
    data_atomic_intents_relevant_actions(Idx, _).

atomic_with_empty_relevant_actions(Idx) :-
    data_atomic_intents_at(Idx),
    not atomic_has_relevant_actions(Idx).

:- atomic_with_empty_relevant_actions(_).

#show atomic_with_empty_relevant_actions/1.


% ---------------------------------------------------------------------------
% P7 -- dependency closure (FIXED: correct atomic id predicate)
% ---------------------------------------------------------------------------
known_atomic(Id) :-
    data_atomic_intents_id(_, Id).

dangling_dep(Idx, Dep) :-
    data_atomic_intents_depends_on_at(Idx, _, Dep),
    not known_atomic(Dep).

:- dangling_dep(_, _).

#show dangling_dep/2.



:- not violation_exists.

violation_exists :- p1_violation.
violation_exists :- p2_violation.
violation_exists :- p3_violation.
violation_exists :- p4_violation.
violation_exists :- required_constraint_unsatisfied(_).