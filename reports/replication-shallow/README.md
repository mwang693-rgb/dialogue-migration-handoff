# Replication, shallow follow-up: the same tests at a shallower depth

This is a registered follow-up to [replication v1](../replication-v1/README.md). It was registered in commit `074e4bb` before its generation ([protocol](../../replication/protocol_shallow.json), [registration](../../data/replication_v1/registration_shallow.json)). Full numbers are in `summary_<model>.json`.

## Why, and what was done

The follow-up was chosen after the k = 4 null for Llama, and the protocol says so. It uses the same units, admitted histories and baseline B/C answers as each model's replication run. Only the steering depth changes, to `round(n·2/7)`:

| Model | Block |
|---|---:|
| Qwen | 8 |
| Llama | 9 |
| Gemma | 12 |

The tests (H1s on rule histories, H2s on open units), the statistics, the 97.5% intervals and the decision rule are the same as in v1. The k = 4 outcomes remain the primary replication results.

## Registered results

| Model (block) | H1s L_sign | H1s L_random | H1s | H2s L_sign | H2s L_random | H2s |
|---|---:|---:|---|---:|---:|---|
| Qwen (8) | +0.044 [−0.015, +0.101] | +0.022 [−0.044, +0.088] | inconclusive | +0.094 [+0.023, +0.161] | +0.013 [−0.048, +0.078] | inconclusive |
| Llama (9) | +0.342 [+0.186, +0.516] | +0.256 [+0.146, +0.376] | **replicates** | +0.255 [+0.139, +0.378] | +0.166 [+0.085, +0.253] | **replicates** |
| Gemma (12) | +0.041 [−0.009, +0.092] | +0.025 [−0.011, +0.062] | inconclusive | +0.033 [−0.019, +0.082] | −0.004 [−0.052, +0.038] | inconclusive |

**Llama-3.1-8B replicates on both registered sets at block 9.** Qwen and Gemma do not replicate at this depth.

## Descriptive

Mean answer tokens on open units at the shallow depth:

| Model | B | C | C+d | C−d | C+random |
|---|---:|---:|---:|---:|---:|
| Qwen | 446 | 373 | 380 | 339 | 380 |
| Llama | 388 | 373 | 457 | 360 | 384 |
| Gemma | 200 | 193 | 196 | 190 | 198 |

On Llama's open units, native and pasted answers are about the same length. Adding d still lengthens pasted answers well past native length. The direction does not need a gap to act on.

Each summary file also repeats the k = 4 numbers for the same units, under `k4_same_units`.
