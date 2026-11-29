# exploratory/probe: the B/C probe

This folder answers "where is the probe?". It holds one basic probe with its weights, and it indexes every other probe-related file in the repository.

**Status: exploratory.** The preregistered probe of [PREREGISTRATION.md §10](../../PREREGISTRATION.md) has never been run. That probe needs nested layer selection and a 199-swap empirical null. Nothing here replaces it.

## What the probe does

For each of the 120 v2.1 histories there is one pair of states, taken at the last prompt token: B (`nat`, native role replay) and C (`flat`, the history pasted into one user message). The probe asks, layer by layer, whether a linear rule can tell B from C. Two probes are fitted:

- **Logistic regression.** Features are standardized with a StandardScaler fitted on the training rows only, then a logistic regression with C = 0.1 is fitted.
- **Mean difference.** The direction is d = mean(B − C). A state is called B when x·d is above the midpoint of the two training class means.

Splits are made over histories, so both rows of a pair always fall in the same fold. The 5 folds are `intervention/directions.py:fold_of`. Its layer-16 fold means of d are therefore the vectors that intervention v1 steered with; the script checks this against `directions.pt` (max abs difference 8e-8). Layer 0 is skipped because B and C end on the same token, so their layer-0 states are identical.

## Results (5-fold test accuracy, 240 rows per request type)

| Layer | LR ordinary | LR change | Mean-diff ordinary | Mean-diff change |
|---:|---:|---:|---:|---:|
| 4–16 | 1.000 | 1.000 | 1.000 | 1.000 |
| 20 | 1.000 | 1.000 | 1.000 | 0.996 |
| 24 | 1.000 | 0.992 | 0.963 | 0.971 |
| 28 | 0.975 | 0.871 | 0.592 | 0.700 |

Paired sign, (B − C)·d > 0, is 1.000 at every layer for both request types. Full numbers are in [summary.json](summary.json).

## Files in this folder

| File | Content |
|---|---|
| `probe_basic.py` | The basic probe (CPU; numpy, torch, scikit-learn). |
| `weights_ordinary.json`, `weights_change.json` | Final probes fitted on all 120 histories, layers 4–28. For each layer they hold: the normalization (`scaler_mean`, `scaler_scale`); the LR in standardized space (`coef`, `intercept`) and in raw space (`w_raw`, `b_raw`); and `mean_diff` with its `mean_diff_threshold`. Floats are float32 with 7 significant digits. |
| `summary.json` | Cross-validated accuracy, presets, package versions and input SHA-256. |

How to use the weights: take the float32 block output h (before the final norm) at the last prompt token, captured as in `confirmation/run_batch.py:capture_feed`. Then `h @ w_raw + b_raw > 0` means B. The standardized form `((h - scaler_mean) / scaler_scale) @ coef + intercept` gives the same predictions.

## Other probe-related files in the repository

All of these are registered; do not edit them.

| File | Content |
|---|---|
| [`analysis/probe.py`](../../analysis/probe.py), [`analysis/splits.py`](../../analysis/splits.py) | Probe code frozen at preregistration: a PyTorch linear probe trained with Adam, BCE and L2. It has never been run on real data. §10 lists two problems: it selects the layer on pooled test accuracy, and its direction does not undo the standardization. |
| [`confirmation/protocol.json`](../../confirmation/protocol.json), key `probe` | Preset grid for the preregistered probe: seeds 0/1/2, lr .001/.01, L2 .0001–.1, 200 epochs, patience 10, 5 folds, 199 permutations, 2000 bootstrap draws. |
| [`PREREGISTRATION.md`](../../PREREGISTRATION.md) §9, §10 | Activation export format and the probe plan. |
| [`confirmation/run_batch.py`](../../confirmation/run_batch.py) `capture_feed` | How the activations were captured on the GPU. |
| [`intervention/directions.py`](../../intervention/directions.py), [`data/intervention_v1/directions_summary.json`](../../data/intervention_v1/directions_summary.json) | Builds the frozen layer-16 steering vectors `directions.pt` (cross-fitted d, same-norm random, own and wrong-history deltas), and records its SHA-256. The `.pt` file is not committed. Rebuild it with `python intervention/directions.py --handoff <dir> --run <v2.1 run> --out <file>`. |

## Inputs (GitHub release, not in the repository)

The `.pt` files are not committed, and every repository file must stay under 10 MB. The inputs are assets of release [`confirmation-v2.1`](https://github.com/mwang693-rgb/dialogue-migration-handoff/releases/tag/confirmation-v2.1):

| Asset | Size | SHA-256 |
|---|---:|---|
| `activations.pt` (ordinary requests, 1920 records) | 28 MB | `c6ec89f3875b434cd406533bd860295b3a10011b30f697f096dfd5a7d498ad92` |
| `activations_change.pt` (change requests, 1920 records) | 28 MB | `13213df4f86d595df80ce5065d696325b0a34f6c9ec03e200c6055e46d56f062` |

Each file holds 120 histories × 2 conditions × 8 layers (0, 4, …, 28) of Qwen2.5-7B-Instruct states (d = 3584).

## Reproduce

```bash
gh release download confirmation-v2.1 -p "activations*.pt" -D runs/probe-inputs
python exploratory/probe/probe_basic.py --activations runs/probe-inputs/activations.pt --out exploratory/probe
python exploratory/probe/probe_basic.py --activations runs/probe-inputs/activations_change.pt --out exploratory/probe
# optional: add --directions <intervention v1 directions.pt> to check the layer-16 fold means
```

Earlier, on 2026-11-26, an uncommitted check used the same LR settings with a different random fold split. At layer 28 it gave 0.983 (ordinary) and 0.879 (change), against 0.975 and 0.871 here. All other layers match.
