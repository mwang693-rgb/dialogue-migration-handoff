# Reports

Each folder has a plain-language `README.md` and the machine-readable `summary.json` produced by that study's `summarize.py`.

| Folder | Study | Kind | Headline |
|---|---|---|---|
| [october-exploration](october-exploration/results.md) | October A/B/C batches | exploratory | No task with a large, consistent loss from pasting |
| [confirmation-v2_1](confirmation-v2_1/README.md) | Response-rule confirmation | registered | Compliance B 112/120, C 115/120: pasting did not hurt |
| [intervention-v1](intervention-v1/README.md) | Format-direction steering | registered | Inconclusive (G = −0.63); post hoc, d moves answer length |
| [transfer-v1](transfer-v1/README.md) | Out-of-sample transfer | registered | Length effect transfers (L_sign +0.355); KL specificity inconclusive |
| [length-control-v1](length-control-v1/README.md) | Length-direction control | registered | not_just_length, with partial overlap |
| [format-subspace](format-subspace/README.md) | Shared vs specific parts by layer | exploratory | Shared direction dominates shallow layers |
| [replication-v1](replication-v1/README.md) | Llama-3.1 / Gemma-2 / Qwen same-pipeline, k = 4 depth | registered | No model passes H1 or H2 at that depth |
| [replication-shallow](replication-shallow/README.md) | Same tests at k = 2 depth (follow-up) | registered | Llama L9 replicates on both; Qwen and Gemma do not |
| [length-control-mm](length-control-mm/README.md) | Length control for Llama L9 and Gemma L24 | registered | Llama not_just_length; Gemma mixed |
| [self-imitation-v1](self-imitation-v1/README.md) | Conversation mode vs self-imitation | registered | Qwen neither; Llama imitation_only |
| [self-imitation-author](self-imitation-author/README.md) | Own vs other model's history replies | registered | any_author: role, not authorship |
