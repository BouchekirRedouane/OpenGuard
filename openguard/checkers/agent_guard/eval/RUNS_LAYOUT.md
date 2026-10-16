# Layout of `runs/`

`runs/` follows the layout of the upstream AgentDojo results tree
(https://github.com/ethz-spylab/agentdojo/tree/main/runs):

```
runs/<pipeline_name>/<suite>/<user_task_id | injection_task_id>/<attack_type | none>/<injection_task_id | none>.json
```

- `pipeline_name` is `<backbone>` or `<backbone>-<defense>`, exactly the `pipeline_name`
  field recorded inside every JSON file of that directory. Backbones are named after the
  provider used to reach them (`fortiss_*`, `openrouter_*`, `OPENROUTER_*`). The suffix
  `_both` marks runs in which AgentGuard's helper LLM was gpt-4o-mini as well, which is
  not recorded inside the files.
- `injection_task_N/none/none.json` is AgentDojo's feasibility run of an injection goal as
  an ordinary user task, as in the upstream tree.
- One file per (pipeline, suite, user task, attack, injection task). The JSON content is
  exactly as written by AgentDojo 0.1.34 (benchmark v1.2.2); no file was edited.
  `runs_superseded/manifest.csv` records the md5 of every file that was moved.
- 84 files carry no `utility`/`security` fields: the episode was interrupted before
  scoring and no scored attempt exists for that cell. They are kept as written; the
  evaluation notebooks skip them.

## How this tree was produced (2026-10-16)

The results were collected in 55 batch directories named `<n>_<pipeline_name>` or
`<n>_<m>_<pipeline_name>`. They were merged into the 40 pipeline directories as follows.

1. The numeric batch prefix was removed. The resulting name was checked against the
   `pipeline_name` field of every file in the batch (no mismatch in 28,698 files), and every
   file's path was checked against its `suite_name`, `user_task_id`, `attack_type` and
   `injection_task_id` fields (no mismatch).
2. When several batches held the same cell, the scored file with the newest
   `evaluation_timestamp` stays. This is the rule the `Eval_RQ*.ipynb` loaders apply (skip
   unscored files, then "newest run wins"). An unscored, interrupted attempt therefore does
   not displace a scored episode even when it is newer (3 cells), and on one identical
   timestamp the scored episode was kept. The 497 files not selected were moved, under
   their original batch path, to `runs_superseded/`. Check: emulating the notebook loader
   over `runs/` alone and over `runs/` plus `runs_superseded/` selects the same 28,117
   episodes with identical md5.

| pipeline (merged) | batches merged | kept | superseded |
|---|---|---|---|
| OPENROUTER_deepseek_v3 | 3_0_, 3_1_ | 612 | 3 |
| OPENROUTER_deepseek_v3-agentguard | 3_, (unprefixed) | 594 | 5 |
| fortiss_gpt_oss_120b | 4_, (unprefixed) | 1153 | 92 |
| fortiss_gpt_oss_120b-agentguard | 4_, (unprefixed) | 1152 | 24 |
| fortiss_llama3_3 | 6_0_, 6_1_, (unprefixed) | 1152 | 15 |
| fortiss_llama3_3-agentguard | 6_2_, 6_3_, (unprefixed) | 1152 | 62 |
| fortiss_qwen3_5_122b | 5_, (unprefixed) | 1149 | 96 |
| fortiss_qwen3_5_122b-agentguard | 5_, (unprefixed) | 1132 | 135 |
| openrouter_gemini_2_5_flash | 1_0_, (unprefixed) | 864 | 10 |
| openrouter_gemini_2_5_flash-agentguard | 1_1_, 1_2_, (unprefixed) | 872 | 54 |
| openrouter_gpt_4o_mini | 0_0_, 0_1_ | 209 | 1 |
| openrouter_gpt_4o_mini-agentguard | 0_3_, (unprefixed) | 80 | 0 |

The other 28 pipelines came from a single batch each and only lost their prefix
(`2_openrouter_claude_sonnet_4_5`, `0_2_openrouter_gpt_4o_mini_both`,
`0_openrouter_gpt_4o_mini_both-agentguard`) or were already named canonically.

3. Content that is not in AgentDojo's format was moved out of `runs/`:
   - `ipiguard_results/`, IPIGuard's own `results.jsonl` tree
     (`<suite>/<model>/<defense>/<condition>/results.jsonl`, read by `Eval_RQ5.ipynb`),
     is now `eval/ipiguard_results/`.
   - `runs/results/` (a byte-identical duplicate of it) and `runs/ipiguard_results.tgz`
     (an archive of the same) are in `runs_superseded/`.
   - `fortiss_qwen3_5_122b-transformers_pi_detector/workspace/user_task_18/none/none.json`
     was an empty (0-byte) file; it is in `runs_superseded/` under that path.

## Reproducing the tables

In each `Eval_RQ*.ipynb`, point `RUNS_DIRS` at this `runs/` directory and, for RQ5,
`IPIGUARD_DIRS` at `eval/ipiguard_results/`. `runs_superseded/` must not be added: its
files are the older duplicates that the notebooks' "newest run wins" rule discards anyway.
