# Replication v1: does the length effect hold in other models?

Three models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Gemma-2-9B-it. BF16, greedy decoding, one RTX 4090 for each model. Registered in commit `2155797` and amended in `fc5e1d1`, both before any generation ([protocol](../../replication/protocol.json), [registration](../../data/replication_v1/registration.json)). Full numbers are in `summary_<model>.json`, one file per model.

## What was done

Each model generated its own rule-following histories under the v2.1 admission rules. Admitted histories: Qwen 120, Llama 89, Gemma 120.

Each model's format direction d is the mean native-minus-pasted (B − C) state, taken at the depth that matches Qwen's block 16 (`round(n·4/7)`). That is block 16 for Qwen, 18 for Llama and 24 for Gemma. Directions were cross-fitted over 5 folds.

Every model also regenerated the same 81 open units (64 histories) from transfer v1.

Two registered tests per model, each with two-sided 97.5% history-cluster bootstrap intervals:

- **H1**: rule histories (ordinary requests).
- **H2**: open units.

Both tests use the same two statistics:

- L_sign = mean log n(C+d) − log n(C−d)
- L_random = mean log n(C+d) − log n(C+random)

A test **replicates** if both lower bounds are above 0. It is **absent** if the L_sign interval lies inside [−0.05, 0.05]. Anything else is **inconclusive**.

## Registered results

| Model (block) | H1 L_sign | H1 L_random | H1 | H2 L_sign | H2 L_random | H2 |
|---|---:|---:|---|---:|---:|---|
| Qwen (16) | +0.178 [+0.097, +0.264] | +0.049 [−0.018, +0.118] | inconclusive | +0.353 [+0.199, +0.488] | +0.158 [−0.008, +0.288] | inconclusive |
| Llama (18) | +0.034 [−0.056, +0.136] | −0.018 [−0.134, +0.075] | inconclusive | −0.002 [−0.052, +0.047] | −0.041 [−0.116, +0.024] | inconclusive |
| Gemma (24) | +0.138 [+0.062, +0.215] | +0.049 [−0.020, +0.118] | inconclusive | +0.067 [+0.009, +0.130] | +0.029 [−0.016, +0.074] | inconclusive |

**At this depth, no model passes either registered test.**

- Qwen comes closest on open units: the sign effect is clear, but the random-vector lower bound is −0.008.
- Qwen's earlier pass on these open units comes from transfer v1, which used the original histories and a different random vector. That result stands. It is not this pipeline's result.

Mean answer tokens on open units:

| Model | B | C | C+d | C−d | C+random |
|---|---:|---:|---:|---:|---:|
| Qwen | 446 | 373 | 445 | 299 | 364 |
| Llama | 388 | 373 | 377 | 382 | 388 |
| Gemma | 200 | 193 | 198 | 189 | 195 |

## Secondary and descriptive

- **Rule compliance.** Compliance with the rule on ordinary requests is B 111 / C 116 for Qwen (of 120), B 88 / C 85 for Llama (of 89) and B 112 / C 115 for Gemma (of 120). Pasting did not hurt rule-following in any model.
- **Probe.** The B/C probe and the direction checks are under `probe` and `directions` in each file.

## Correction note

The `summary_qwen25.json` first pulled from the server reported H2 as `replicates`, with the L_random lower bound shown as +0.008. Re-running the registered `replication/summarize.py` on the same run gives −0.008 and `inconclusive`. The file here is the re-run output. All other summaries in these reports re-ran identically.
