# self_imitation/: conversation mode vs self-imitation

Question: why does the native-minus-pasted format direction d lengthen answers?

- **(A) Conversation mode.** Native role turns make the model write longer by default.
- **(B) Self-imitation.** In native role turns the model continues at the length of "its own" earlier replies, and d controls how strongly.

The test rewrites every assistant reply of the 81 open-unit histories twice, using the same model: a very short version (one or two sentences) and a very long version (three to four paragraphs). It then measures four things:

- the native-minus-pasted length gap with short histories (T1);
- the effect of d with short histories (T2);
- how much the gap grows from short to long histories (T3);
- how much the effect of d grows from short to long histories (T4).

Two models, at the depths where d reliably lengthens open-ended answers: Qwen2.5-7B at layer 16 and Llama-3.1-8B at layer 9. See [protocol.json](protocol.json).

**Registered files.** Hashes are in `data/self_imitation_v1/registration.json`, so do not edit them.

| File | Role |
|---|---|
| `protocol.json` | Hypotheses, rewrite prompts, conditions, tests and the decision rule (mode / imitation / both / neither). |
| `run.py` | GPU. Phase 1 writes the rewrites; phase 2 generates B, C, C+d and C−d for each history version. Both phases can resume. |
| `summarize.py` | CPU. Runs the manipulation check, T1–T4 with 97.5% history-cluster intervals, the decision, and descriptive extras (the original-history point, rewrite statistics). |
| `freeze.py` | Writes the registration. |

```bash
python self_imitation/run.py --family qwen25 --model <model> --run <registered run-qwen25> --open-units <open_units.jsonl> --registration data/self_imitation_v1/registration.json --out runs/si-qwen25
python self_imitation/summarize.py --run runs/si-qwen25 --registered-run <registered run-qwen25>
```
