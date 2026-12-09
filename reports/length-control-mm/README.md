# Length control, multi-model: is d just a length knob in Llama and Gemma?

This repeats [length control v1](../length-control-v1/README.md) for two more models:

- Llama-3.1-8B-Instruct at block 9
- Gemma-2-9B-it at block 24

Each model is tested at the depth where its open-unit steering effect was strongest. These depths were chosen after seeing the replication results, and the protocol says so.

The study was registered in commit `fa4feeb` before any generation ([protocol](../../length_control_mm/protocol.json), [registration](../../data/length_control_mm_v1/registration.json)). Decisions use v1's `stats` and `decide` unchanged, with 95% history-cluster intervals over the 81 open units (64 histories). Full numbers are in `summary_<model>.json`.

## What was done

For each model, build its own "detailed vs brief" instruction direction l, as in v1. Then split the model's format direction d into two parts:

- **d_par**: the part of d along l.
- **d_perp**: the rest of d.

The control vector **len** is l rescaled to the norm of d.

Seven conditions: B, C, C+d, C+d_perp, C−d_perp, C+d_par and C+len.

## Registered results

| Model | cos(d, l) | M (control valid) | L_perp | S_len | Decision |
|---|---:|---:|---:|---:|---|
| Llama (9) | 0.12 | +0.253 [+0.177, +0.328] | +0.210 [+0.124, +0.306] | +0.151 [+0.115, +0.184] | **not_just_length** |
| Gemma (24) | 0.08 | +0.535 [+0.413, +0.655] | +0.017 [−0.043, +0.081] | +0.379 [+0.327, +0.428] | **mixed** |

**Llama.**

- With its length component removed, d still lengthens answers.
- C+d stays much closer to native than a pure length push does.
- This matches the Qwen result.

**Gemma.**

- The length control works.
- d_perp does not lengthen answers: the interval for L_perp includes 0.
- C+d is still closer to native than C+len.
- d itself shifts length very little (+0.038), and that small shift comes from the d_par overlap (+0.058), not from d_perp (+0.021, interval includes 0).

## Descriptive

Mean answer tokens:

| Model | B | C | C+d | C+d_perp | C−d_perp | C+d_par | C+len |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama | 388 | 373 | 457 | 432 | 365 | 383 | 476 |
| Gemma | 200 | 193 | 198 | 194 | 196 | 203 | 326 |

Mean teacher-forced KL to native (nats/token):

| Model | C+d | C+len |
|---|---:|---:|
| Llama | 0.064 | 0.087 |
| Gemma | 0.086 | 0.221 |

The C+d answers match the registered replication runs token for token on all 81 units, for both models.
