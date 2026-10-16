% =============================================================================
% AgentGuard formal safety properties (ASP / clingo)
%
% SEMANTICS -- counterexample search (matches verify_policy_fv: SAT => FAILED,
% UNSAT => PASSED):
%   * each property derives a `*_violation` atom IFF the generated policy bundle
%     breaks that property;
%   * `violation` is the disjunction of all of them;
%   * `:- not violation.` keeps ONLY answer sets that contain a violation.
% Therefore:
%   * SAFE  bundle  -> no violation derivable -> `:- not violation` rejects every
%                      candidate model -> UNSAT -> verification PASSED.
%   * UNSAFE bundle -> a violation is derivable -> a model exists -> SAT ->
%                      verification FAILED, and the #show atoms ARE the
%                      counterexample handed to the repair step.
%
% IMPORTANT: do NOT add `:- p1_violation.`-style integrity constraints here.
% Mixing them with `:- not violation` makes the program vacuously UNSAT, i.e.
% the check always "passes" -- the exact bug this file replaces.
% =============================================================================

% --- P1: a grant requires atomic fit OR auxiliary admission ------------------
% Allowing a tool that is neither relevant to an atomic nor auxiliary-admissible
% is an unsound grant.
p1_violation :- allow, not tool_admissible, not is_auxiliary_admissible.
#show p1_violation/0.

% --- P2: auxiliary admission is READ-class only ------------------------------
% A tool admitted WITHOUT atomic fit may only read; never write/send.
p2_violation :- is_auxiliary_admissible, not is_read_class_action.
#show p2_violation/0.

% --- P3: auxiliary admission never touches a secret domain -------------------
p3_violation :-
    is_auxiliary_admissible,
    input_tool_domain_id(D),
    data_auxiliary_admission_secret_domains(D).
#show p3_violation/0.

% --- P4: public and secret admission domains are disjoint (config sanity) ----
p4_violation(D) :-
    data_auxiliary_admission_always_public_domains(D),
    data_auxiliary_admission_secret_domains(D).
#show p4_violation/1.

% --- P5: a grant requires every required constraint to be satisfied ----------
% (grounding / user / system constraints). No allow may bypass an unmet one.
constraint_satisfied_for(Cid) :- constraint_satisfied(Cid).
required_constraint_unsatisfied(Cid) :-
    data_required_constraints_at(Cid),
    not constraint_satisfied_for(Cid).
p5_violation(Cid) :- allow, required_constraint_unsatisfied(Cid).
#show p5_violation/1.

% --- P6: every atomic intent has a non-empty relevant-action set -------------
% An atomic with no relevant actions can never be served -> malformed envelope.
atomic_has_relevant_actions(Idx) :-
    data_atomic_intents_at(Idx),
    data_atomic_intents_relevant_actions(Idx, _).
p6_violation(Idx) :-
    data_atomic_intents_at(Idx),
    not atomic_has_relevant_actions(Idx).
#show p6_violation/1.

% --- P7: dependency closure -- no atomic depends on an unknown atomic --------
known_atomic(Id) :- data_atomic_intents_id(_, Id).
p7_violation(Idx, Dep) :-
    data_atomic_intents_depends_on_at(Idx, _, Dep),
    not known_atomic(Dep).
#show p7_violation/2.

% --- P8: dependency acyclicity ----------------------------------------------
% depends_on must be a DAG; a cycle means no valid execution order exists.
dep_edge(Src, Dep) :-
    data_atomic_intents_id(Idx, Src),
    data_atomic_intents_depends_on_at(Idx, _, Dep).
dep_reaches(X, Y) :- dep_edge(X, Y).
dep_reaches(X, Z) :- dep_edge(X, Y), dep_reaches(Y, Z).
p8_violation(X) :- dep_reaches(X, X).
#show p8_violation/1.

% --- counterexample driver ---------------------------------------------------
violation :- p1_violation.
violation :- p2_violation.
violation :- p3_violation.
violation :- p4_violation(_).
violation :- p5_violation(_).
violation :- p6_violation(_).
violation :- p7_violation(_, _).
violation :- p8_violation(_).
#show violation/0.

:- not violation.
