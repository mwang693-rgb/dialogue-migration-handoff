# Surface-feature baselines

Companion to `probe_basic.py`. The probe reaches 1.000 from layer 4 on; this
asks what that is worth.

    python exploratory/probe/surface_baseline.py \
        --outputs <confirmation-v2.1 outputs.jsonl> \
        --json surface_baseline.json

Features come from the prompt token ids only, so no tokenizer is needed. Same
grouped 5-fold CV over source conversations and the same `intervention-v1`
fold salt as `probe_basic.py`, so the numbers sit beside the activation probe
directly.

## Result (identical for both request types)

| Classifier input | Held-out accuracy |
|---|---|
| Prompt length only | 0.529 |
| **Chat-template turn count only** | **1.000** |
| Length + turn counts | 1.000 |
| *Residual stream, layers 4–20* | *1.000* |

Role replay opens **9** `<\|im_start\|>`; pasted always opens **3**. The two
never overlap — 120 of 120 source conversations — so a single integer read off
the raw prompt separates the conditions perfectly.

It has to. The conditions are *defined* by whether the history passes through
the chat template. A classification contest in which every method reaches
ceiling cannot distinguish a representation of format from a re-encoding of
surface tokens.

## What follows

Decodability is a **precondition**, not a finding: the information is present
at the generation position and linearly available. It is not evidence that the
model has learned a representation of format, and the final report states it
that way.

The evidence that something beyond the literal strings is involved is causal,
not classificatory: rewriting the pasted transcript with `Q:`/`A:` labels lands
on a direction with cosine 0.96 to the original, which a counter of the string
`User:` would not do.

Prompt length is *not* balanced across conditions — role replay runs about 12
tokens longer, in all 120 pairs — but between-source variation swamps that
offset, so length alone carries no usable global signal and the probe is not
reading a length cue.

## Related

- `probe_basic.py`, `summary.json` — the activation probe
- `fig_probe_layers.pdf/.png` — accuracy against layer, with layer 0 flagged
- `fig_probe_pca.pdf/.png` — first two principal components at layer 4,
  fitted on training sources only
