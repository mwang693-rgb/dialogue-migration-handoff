# length_control_mm/: length-direction control on Llama-3.1 and Gemma-2

Question: is each model's own format direction d just its "be more detailed" instruction direction l (Stolfo et al., ICLR 2025)? This repeats [length control v1](../length_control/README.md) (Qwen) on the two replication models, at the depth where each model's open-unit steering effect was strongest: Llama layer 9, Gemma layer 24. The protocol states that these depths were chosen after seeing the replication results.

**Registered files.** Hashes are in `data/length_control_mm_v1/registration.json`, so do not edit them. The decision rule and statistics are those of v1, computed by calling `length_control/summarize.py` unchanged.

| File | Role |
|---|---|
| `protocol.json` | Models, depths, vectors, conditions and the decision rule (copied from v1). |
| `build.py` | Builds `<family>/vectors.pt` from the replication run's d and the length direction l from `exploratory/length_direction_multimodel.py`, and decomposes d into d_par and d_perp. Writes the hashes of every source into `manifest.json`. CPU. |
| `freeze.py` | Writes the registration. |
| `run.py` | GPU. Reuses the registered B and C answers; generates C+d (checked against the registered stream), C+d_perp, C−d_perp, C+d_par and C+len; computes teacher-forced KL along B. |
| `summarize.py` | CPU. Gives the decision per model with v1's `stats` and `decide`. |

```bash
python length_control_mm/build.py --family llama31 --run <run-llama31> --l-file <l_llama31.pt> --out <inputs>
python length_control_mm/run.py --family llama31 --model <model> --run <run-llama31> --open-units <open_units.jsonl> --inputs <inputs> --registration data/length_control_mm_v1/registration.json --out runs/lcmm-llama31
python length_control_mm/summarize.py --run runs/lcmm-llama31
```
