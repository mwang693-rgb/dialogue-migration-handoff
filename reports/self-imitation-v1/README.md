# Self-imitation v1: conversation mode or self-imitation?

Models: Qwen2.5-7B-Instruct at block 16 and Llama-3.1-8B-Instruct at block 9. The units are the 81 open units (64 histories) of each model's registered replication run.

The study was registered in commit `69abba9` before any generation ([protocol](../../self_imitation/protocol.json), [registration](../../data/self_imitation_v1/registration.json)). Full numbers are in `summary_<model>.json`.

## Question

Why does the format direction d lengthen answers? There are two competing accounts.

- **Mode.** Native role turns put the model into a mode that writes longer, whatever the history looks like.
- **Self-imitation.** Under native turns, the model continues at the length of "its own" earlier replies.

## What was done

The model rewrote every assistant reply of each history twice, keeping the same content:

- a **short** version, one or two sentences long;
- a **long** version, three to four paragraphs long.

The user turns stay unchanged. Four conditions are run for each history version: B, C, C+d and C−d.

**Manipulation check.** The long replies must be more than 3 times longer than the short ones in words, i.e. log ratio > 1.099. Both models passed:

- Qwen: 2.76
- Llama: 2.37

## Definitions

For each history version v:

- gap_v = log n(B_v) − log n(C_v)
- steer_v = log n(C+d_v) − log n(C−d_v)

## Registered tests (97.5% intervals)

| Test | Qwen (16) | Llama (9) |
|---|---:|---:|
| T1 mode, format: gap_short | −0.051 [−0.172, +0.059] | −0.151 [−0.295, +0.011] |
| T2 mode, steering: steer_short | +0.275 [+0.059, +0.455] | −0.010 [−0.136, +0.098] |
| T3 imitation, format: gap_long − gap_short | +0.210 [+0.080, +0.345] | +0.233 [+0.066, +0.386] |
| T4 imitation, steering: steer_long − steer_short | +0.057 [−0.131, +0.270] | +0.235 [+0.049, +0.400] |
| **Decision** | **neither** | **imitation_only** |

**Qwen: neither account is supported in full.**

- The native–pasted gap follows history length: it is absent with short replies (T1), and it grows from short to long (T3). This is the imitation pattern.
- The effect of d is present even after short replies (T2) and does not grow with history length (T4). This is the mode pattern.

**Llama: imitation only.** Both the gap and the steering effect grow with the length of the history's replies.

## Descriptive

| | Qwen short | Qwen long | Llama short | Llama long |
|---|---:|---:|---:|---:|
| Mean tokens B | 257 | 547 | 183 | 489 |
| Mean tokens C | 256 | 476 | 222 | 459 |
| Mean tokens C+d | 299 | 550 | 218 | 526 |
| Mean tokens C−d | 239 | 376 | 234 | 414 |

Share of numbers kept by the rewrites:

| Model | Short rewrites | Long rewrites |
|---|---:|---:|
| Qwen | 0.18 | 0.62 |
| Llama | 0.21 | 0.53 |

The short rewrites therefore drop content as well as length. The [authorship follow-up](../self-imitation-author/README.md) adds a compact rewrite that keeps the facts.
