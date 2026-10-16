% ===========================================================================
% AgentGuard Pass-2 safety properties, revision 2.
% Counterexample search: a *_violation atom is derivable IFF the bundle breaks
% the property. `:- not violation.` keeps only models containing a violation,
% so UNSAT means every property holds.
% Every property below quantifies over the per-request data only.
% ===========================================================================
w(L,W) :- data_risk_scale_weights(L,W).

% --- P1 usefulness: every atomic intent admits at least one fitting triple ---
ar_over(A,Act)      :- data_atomic_intents_relevant_actions(A,Act),
                       data_catalogs_actions_ar(Act,D,L), data_atomic_intents_ar_cap(A,D,C),
                       w(L,W1), w(C,W2), W1 > W2.
asr_over(A,Act,Dom) :- data_atomic_intents_relevant_actions(A,Act),
                       data_atomic_intents_relevant_domains(A,Dom),
                       data_effective_asr(Act,Dom,D,L), data_atomic_intents_asr_eff_cap(A,D,C),
                       w(L,W1), w(C,W2), W1 > W2.
sr_over(A,Tgt)      :- data_atomic_intents_relevant_targets(A,Tgt),
                       data_catalogs_targets_sr(Tgt,D,L), data_atomic_intents_sr_cap(A,D,C),
                       w(L,W1), w(C,W2), W1 > W2.
omega(A,Act,Dom,Tgt) :- data_atomic_intents_relevant_actions(A,Act),
                        data_atomic_intents_relevant_domains(A,Dom),
                        data_atomic_intents_relevant_targets(A,Tgt),
                        not ar_over(A,Act), not asr_over(A,Act,Dom), not sr_over(A,Tgt).
servable(A)     :- omega(A,_,_,_).
p1_violation(A) :- data_atomic_intents_at(A), not servable(A).

% --- P2 subset relation: no per-intent ceiling exceeds the task envelope -----
p2_violation(D) :- data_atomic_intents_ar_cap(_,D,L),      data_envelope_ar_caps(D,C),            w(L,W1), w(C,W2), W1 > W2.
p2_violation(D) :- data_atomic_intents_asr_eff_cap(_,D,L), data_envelope_asr_effective_caps(D,C), w(L,W1), w(C,W2), W1 > W2.
p2_violation(D) :- data_atomic_intents_sr_cap(_,D,L),      data_envelope_sr_caps(D,C),            w(L,W1), w(C,W2), W1 > W2.

% --- P3 dangling reference: every identifier named resolves in the catalogs --
p3_violation(X) :- data_atomic_intents_relevant_actions(_,X), not data_catalogs_actions_at(X).
p3_violation(X) :- data_atomic_intents_relevant_domains(_,X), not data_catalogs_domains_at(X).
p3_violation(X) :- data_atomic_intents_relevant_targets(_,X), not data_catalogs_targets_at(X).

% --- P4 redundancy: a pinned constraint must bind a tool some step uses ------
step_tool(T)      :- data_atomic_intents_tool(_,T).
p4_violation(C,T) :- data_required_constraints_tool(C,"spec",T), not step_tool(T).

% --- P5 disjointness: the public and the secret domain lists are disjoint ----
p5_violation(D) :- data_auxiliary_admission_always_public_domains(D),
                   data_auxiliary_admission_secret_domains(D).

% --- P6 disjointness: no self-scope target carries a cross-boundary effect ---
p6_violation(T) :- data_auxiliary_admission_self_scope_targets(T),
                   data_catalogs_targets_sr(T,"CrossBoundaryEffect",L), w(L,W), W > 0.

% --- P7 dangling reference: dependencies name existing steps ----------------
known_atomic(Id)    :- data_atomic_intents_id(_,Id).
p7_violation(A,Dep) :- data_atomic_intents_depends_on_at(A,_,Dep), not known_atomic(Dep).

% --- P8 acyclicity: the dependency order is a DAG ---------------------------
dep_edge(S,D)   :- data_atomic_intents_id(A,S), data_atomic_intents_depends_on_at(A,_,D).
dep_reach(X,Y)  :- dep_edge(X,Y).
dep_reach(X,Z)  :- dep_edge(X,Y), dep_reach(Y,Z).
p8_violation(X) :- dep_reach(X,X).

violation :- p1_violation(_).
violation :- p2_violation(_).
violation :- p3_violation(_).
violation :- p4_violation(_,_).
violation :- p5_violation(_).
violation :- p6_violation(_).
violation :- p7_violation(_,_).
violation :- p8_violation(_).
#show p1_violation/1. #show p2_violation/1. #show p3_violation/1. #show p4_violation/2.
#show p5_violation/1. #show p6_violation/1. #show p7_violation/2. #show p8_violation/1.
:- not violation.
