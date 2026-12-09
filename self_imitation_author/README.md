# self_imitation_author/: does the gap follow only the model's own replies?

A follow-up to [self_imitation/](../self_imitation/README.md), run on Qwen2.5-7B with d at block 16. It was registered separately after the Qwen v1 result was seen.

In v1 the native-minus-pasted length gap was absent with very short history replies and present with original and long ones. The effect of d did not depend on reply length.

**Question.** Does the gap follow reply length only when the replies are Qwen's own?

**Design.** For each of the 81 open units, the user turns stay fixed and only the assistant replies change:

| Level | History replies |
|---|---|
| `other_short`, `other_original`, `other_long` | Llama-3.1-8B's history for the same user turns, plus its own short and long rewrites from v1 |
| `own_short`, `own_long` | Qwen's v1 rewrites; the answers are taken from the v1 run |
| `own_original` | Qwen's history, regenerated here as a within-run anchor |
| `own_compact` | New: Qwen rewrites its replies as compactly as possible while keeping every fact (descriptive content check) |

Each level gets B, C, C+d and C−d.

**Tests.** The per-unit slope is the slope of the gap on log prior-reply words over three levels.

- A1 = slope_own − slope_other.
- A2 = slope_other.

Both use 97.5% history-cluster intervals. The outcome is `own_only`, `any_author`, `partial` or `inconclusive`. See [protocol.json](protocol.json).

**Registered files.** Hashes are in `data/self_imitation_author_v1/registration.json`, so do not edit them.

```bash
python self_imitation_author/run.py --model <qwen> --run <registered run-qwen25> --other-run <registered run-llama31> --other-rewrites <v1 run-llama31>/rewrites.jsonl --open-units <open_units.jsonl> --registration data/self_imitation_author_v1/registration.json --out runs/sia-qwen25
python self_imitation_author/summarize.py --run runs/sia-qwen25 --v1-run <v1 run-qwen25> --registered-run <registered run-qwen25> --other-run <registered run-llama31> --other-rewrites <v1 run-llama31>/rewrites.jsonl --open-units <open_units.jsonl>
```
