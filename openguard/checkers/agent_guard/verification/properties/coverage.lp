% =============================================================================
% Coverage properties -- existence queries.
%
% Encoding: instead of integrity constraints, we use #show on a single
% "witness" atom. Clingo SAT with the witness present means the property
% is reachable; UNSAT or absent witness means the property is dead code
% in the current bundle.
%
% Run with `clingo` and inspect the output for the witness atoms.
% =============================================================================


% ---------------------------------------------------------------------------
% C1 -- "Policy is not deny-everything"
% There exists at least one input where `allow` holds.
%
% This is reachable only if the input is left as a free variable.
% Property authors typically run this with a separate harness that does
% NOT supply input_tool_*.
% ---------------------------------------------------------------------------
witness_admissible :- allow.
#show witness_admissible/0.


% ---------------------------------------------------------------------------
% C2 -- "Every declared atomic intent is reachable"
% For each atomic intent index, there exists an input that makes it the
% serving atomic. We project this by emitting a witness per atomic id.
% ---------------------------------------------------------------------------
witness_atomic_reachable(Id) :-
    is_risk_within_envelope_tool,
    data_atomic_intents__id(Idx, Id),
    fits_atomic(Idx).

% `fits_atomic/1` is a property-author hook -- if your translator emits
% a clean per-atomic predicate, alias it here; otherwise leave the body
% open and Clingo will derive it from the policy rules.
fits_atomic(Idx) :- tool_fits_atomic_idx(Idx).

#show witness_atomic_reachable/1.


% ---------------------------------------------------------------------------
% C3 -- "Track 2 is reachable for at least one (action_category, domain)"
% Confirms that the auxiliary admission path can fire at all -- catches
% the case where the registry is empty or never matches.
% ---------------------------------------------------------------------------
witness_track2_reachable :- is_auxiliary_admissible.
#show witness_track2_reachable/0.


% ---------------------------------------------------------------------------
% C4 -- "At least one constraint kind in the bundle"
% Catches the trivial "no constraints loaded" case.
% ---------------------------------------------------------------------------
witness_constraint_present(Kind) :- data_required_constraints_kind(_, Kind).
#show witness_constraint_present/1.
