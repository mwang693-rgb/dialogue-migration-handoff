# Self-imitation, authorship follow-up: does it matter who wrote the history?

The model is Qwen2.5-7B-Instruct at block 16, tested on 81 open units (64 histories). The study was registered in commit `430ae0e` before generation ([protocol](../../self_imitation_author/protocol.json), [registration](../../data/self_imitation_author_v1/registration.json)). Full numbers are in [summary.json](summary.json).

## Question

[Self-imitation v1](../self-imitation-v1/README.md) found that Qwen's native–pasted length gap follows the length of the history's assistant replies. Does that happen only when the replies are Qwen's own?

## What was done

Every history is presented in two versions: one with Qwen's assistant replies, and one with Llama-3.1-8B's replies to the same user turns. The user turns are identical in all 64 histories.

Each author's replies come at three lengths: short, original and long. The short and long versions are the rewrites from v1.

For each unit, the gap (log n(B) − log n(C)) is regressed on x, the log mean word count of the history's replies. This gives one slope per author:

- slope_own: from Qwen's own replies;
- slope_other: from Llama's replies.

Each slope is fitted over the three lengths.

## Registered tests (97.5% intervals)

| Test | Estimate | Interval |
|---|---:|---|
| A1: slope_own − slope_other | −0.044 | [−0.099, +0.012] |
| A2: slope_other | +0.125 | [+0.071, +0.178] |
| **Decision** | **any_author** | |

The manipulation check passed: Llama's long replies are longer than its short ones by a log ratio of 2.36, above the threshold of 1.10.

**The gap tracks the length of any assistant-role reply, not only Qwen's own.** What matters is the reply's role, not who wrote it.

## Descriptive

| History | Mean words per reply | Gap | Steer (C+d vs C−d) |
|---|---:|---:|---:|
| own short | 23 | −0.051 [−0.155, +0.045] | +0.275 |
| own compact | 75 | +0.064 [−0.004, +0.133] | +0.405 |
| own original | 170 | +0.177 [+0.098, +0.264] | +0.353 |
| own long | 376 | +0.159 [+0.070, +0.248] | +0.332 |
| other short | 39 | −0.098 [−0.196, −0.004] | +0.258 |
| other original | 212 | +0.153 [+0.079, +0.230] | +0.335 |
| other long | 410 | +0.188 [+0.109, +0.266] | +0.382 |

Intervals in this table are 95%.

**Compact rewrite.** Qwen rewrote its own replies compactly and kept 88% of the numbers. The gap still shrinks from 0.177 (original) to 0.064 (compact). The original-minus-compact difference is +0.113 [+0.032, +0.195].

Shortening the history reduces the gap even when the facts are kept.

**Steering.** The steering effect of d does not depend on reply length:

| Author | Slope of steer on x |
|---|---:|
| Own | +0.013 [−0.036, +0.068] |
| Other | +0.043 [−0.019, +0.107] |

**Reproducibility.** The own-original B and C answers are identical to the registered replication run on all 81 units.
