% =============================================================================
% Bundle integrity -- structural checks expressed entirely in ASP.
%
% These don't need the Rego policy at all; they run against `data.json`
% facts emitted by data_translator.py. They duplicate the Python-side
% checks but are useful when you want a single Clingo invocation to
% cover both data and policy properties.
% =============================================================================


% ---------------------------------------------------------------------------
% I1 -- "Every constraint kind in required_constraints is registered"
% The registered set should be supplied via:
%   registered_kind("time_window"). registered_kind("approval_required"). ...
% (Driver can read it from constraint_registry.py and emit one fact per kind.)
% ---------------------------------------------------------------------------
unregistered_constraint(Cid, Kind) :-
    data_required_constraints_kind(Idx, Kind),
    data_required_constraints__id(Idx, Cid),
    not registered_kind(Kind).

:- unregistered_constraint(_, _).
#show unregistered_constraint/2.


% ---------------------------------------------------------------------------
% I2 -- "Every action_id in atomic.relevant_actions exists in the catalog"
% ---------------------------------------------------------------------------
known_action(A) :- data_catalogs_actions_field(_, A, _).

unknown_action_in_relevance(Idx, A) :-
    data_atomic_intents_relevant_actions(Idx, A),
    not known_action(A).

:- unknown_action_in_relevance(_, _).
#show unknown_action_in_relevance/2.


% ---------------------------------------------------------------------------
% I3 -- "Every (action, domain) referenced in atomics has an
% effective_asr entry"
% ---------------------------------------------------------------------------
has_effective_asr(Act, Dom) :-
    data_effective_asr_field(_, Act, _),
    data_effective_asr_field(_, Dom, _).

missing_effective_asr(Act, Dom) :-
    data_atomic_intents__id(Idx, _),
    data_atomic_intents_action_id(Idx, Act),
    data_atomic_intents_domain_id(Idx, Dom),
    not has_effective_asr(Act, Dom).

:- missing_effective_asr(_, _).
#show missing_effective_asr/2.


% ---------------------------------------------------------------------------
% I4 -- "depends_on DAG has no cycles"
% Implemented as: there is no atomic that transitively depends on itself.
% ---------------------------------------------------------------------------
dep_step(Idx, DepId) :-
    data_atomic_intents_depends_on_at(Idx, _, DepId).

% Transitive closure.
dep_reach(A, B) :- data_atomic_intents__id(Idx, A), dep_step(Idx, B).
dep_reach(A, B) :- dep_reach(A, X),
                   data_atomic_intents__id(IdxX, X),
                   dep_step(IdxX, B).

dep_cycle(A) :- dep_reach(A, A).

:- dep_cycle(_).
#show dep_cycle/1.
