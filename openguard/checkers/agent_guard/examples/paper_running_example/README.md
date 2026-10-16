# Running example of the CSF paper (Appendix B)

Reproduces the policy bundle and the six decisions shown in the paper's
"Task Policy Rules and Data" appendix.

    python3 gen_rent_bundle.py     # writes rent_data.json and rent_rules.rego
    python3 cases.py               # evaluates the six invocations with OPA

`gen_rent_bundle.py` runs the deterministic half of the synthesis pipeline
(score_all -> amplify -> build_envelope -> compute_relevant_sets ->
generate_policy_bundle) on the two atomic intents of the paper's Example 1.
No LLM call is made; the atomic intents are given explicitly so the bundle is
reproducible.

`cases.py` needs the `opa` binary on PATH (tested with v0.68.0).
