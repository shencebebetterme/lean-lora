# Lean LoRA

Check LoRA merges against the original projections and verify which adapter ran on each row of a PEFT batch.

[简体中文](README.zh-CN.md) · [Mixed batch guide](docs/mixed.md) · [Check merged weights](#certify-a-peft-capture) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **A caller swapped the LoRA adapter names on two rows. All 60 recorded PEFT output values stayed the same.**

When batching requests for different adapters, compare the requested name on each row with the name that reached the PEFT layer. This check identifies the two misrouted rows and gives an input that separates the adapters.

Run from the repository root with [Lean 4.35.0](lean-toolchain) and the Python 3.10+ standard library. Offline replay needs no PyTorch, PEFT or model download.

```bash
lake build Lora.Mixed
python3 -S scripts/verify_mixed.py examples/mixed.json

# Counterexample, expected exit 1
python3 -S scripts/verify_mixed.py examples/mixed-bad.json
```

| [Verifier](scripts/verify_mixed.py) input | `route_mismatches` | `output_mismatches` | Exit |
| --- | ---: | ---: | --- |
| [Requested routes](examples/mixed.json) | 0 | 0 | `0` |
| [Names swapped on rows 0 and 1](examples/mixed-bad.json) | 2 | 0 | `1` · `routing mismatch` |

The [capture script](scripts/capture_mixed.py#L120-L125) deliberately swaps the names sent to the layer. Both rows contain `[7,4,0]`. Rank-one `amber` and rank-two `blue` each add `[6,12]` on that input. The gathered tensors, adapter counts and all five recorded output matrices (six rows of two values each) stay unchanged.

**Row 0 requested `amber`. The layer hook saw `blue`.** The [counterexample certificate](scripts/verify_mixed.py#L232) uses `[1,0,0]`, where the first output should be `7/2` and the dispatched adapter gives `3/2`. Restore `adapter_names` to request order and capture the batch again.

[Lean](Lora/Mixed.lean#L236) reasons about one evaluation-mode projection in exact rational arithmetic. It trusts the intended requests and hook recordings. Input, certificate or kernel replay errors return `2`.

[Save a mixed batch proof and check a partial merge](#mixed-peft-batches-and-simultaneous-adapters) · [Project proof replays](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-lora)

## What the proof covers

For a single adapter, the [merge proof](Lora/Merge.lean#L112) connects entrywise checks of stored weights with equivalent projections for every rational input. The verifier checks [measured PEFT CPU outputs](examples/peft.json) separately, and a [half-precision counterexample](examples/half/observed.json) shows where rounding changes the result.

For evaluation with fixed base bias, write `W : out × in`, `A : r × in`, `B : out × r`. The column-vector convention gives

```text
separate(x) = W x + bias + s B (A x)
merged(x)   = (W + s B A) x + bias
```

The [PEFT LoRA guide](https://huggingface.co/docs/peft/en/package_reference/lora) describes both storage orders and scaling rules. The replay follows PEFT 0.22.0's [scale selection](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L282-L285), [weight update and evaluation](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L1146-L1205).

| Result | Lean entry |
| --- | --- |
| The finite sums in `(BA)x` and `B(Ax)` agree for arbitrary dimensions. | [apply_mul](Lora/Algebra.lean) |
| For positive rank, ordinary LoRA uses `s = alpha / r`. The rational rsLoRA profile accepts `r = k²`, `k > 0` and uses `s = alpha / k`. | [Rule.standard_spec and Rule.stabilized_spec](Lora/Merge.lean#L33-L44) |
| `fan_in_fan_out=true` stores base and merged weights as `[in,out]`. The update is `s Aᵀ Bᵀ`. A and B keep their original shapes. | [stored_delta_transposed](Lora/Merge.lean#L76) |
| Merge preserves outputs, subtraction undoes merge, and independent updates commute under exact arithmetic. | [unmerge_merge, merge_commute and merge_equivalent](Lora/Merge.lean#L93-L116) |
| A candidate passes the coefficient check iff it gives the separate result for **every** rational input. A differing coefficient supplies a failing basis vector. | [accepts_iff_all_inputs and entry_mismatch_witness](Lora/Merge.lean#L136-L158) |
| The executable verdict on a typed case also checks the claimed scale and sample output. | [Case.valid_iff](Lora/Check.lean#L31) and [report_iff](Lora/Wire.lean#L132) |

## Try it

With Lean 4.35.0 and Python 3.10+ already installed, the default suite runs offline. No extra Lean package, model download or GPU is required.

```bash
./scripts/check.sh
lake exe lora examples/conv1d/case.json
lake exe lora --rounding
```

The transposed example returns scale `3/2` and output `["-11/2","29/2"]`. Try a weight corruption invisible to that sample.

```bash
lake exe lora examples/bad/hidden-weight.json
```

The exit code is 1. Input `[2,-1,0]` never uses the last column. The checker returns logical coordinate `(out=0, in=2)` and a new input `[0,0,1]` that exposes the discrepancy. See the [executable Lean examples](tests/Examples.lean).

## Half-precision rounding

On a real CPU half-precision projection the same input gives **6148** before merging and **6144** after merging. The exact result is **6147**.


## Certify a PEFT capture

```bash
lake build
python3 scripts/verify_peft.py examples/conv1d
work=$(mktemp -d)
python3 scripts/verify_peft.py --emit-lean examples/conv1d > "$work/Conv1D.lean"
python3 scripts/verify_peft.py --certificate "$work/Conv1D.lean" examples/conv1d
# Expected exit 1 for a stored coefficient of 2048 where the exact result is 2049
python3 scripts/verify_peft.py examples/half
# Explicitly certify the failure and the distinguishing input
python3 scripts/verify_peft.py --counterexample examples/half
```

[The verifier](scripts/verify_peft.py) reads six files directly from the directory. These are the PEFT config, adapter checkpoint, base and actual merged Safetensors projections, `input.json` and [`run.json`](examples/conv1d/run.json). The run stores the actual model input, PEFT multiplier and both CPU outputs as little-endian bytes. An ideal export cannot replace a missing candidate or observation.

[Lean](Lora/Peft.lean) decodes the tensor elements and multiplier, including signed zero and subnormals, and checks both weight layouts. [`certified`](Lora/Peft.lean) proves preservation for every rational input and equality of both measured outputs to the exact split result at the sample. [`rejected`](Lora/Peft.lean) supplies a distinguishing basis vector for a bad coefficient. The [half-precision certificate](examples/half/run.json) additionally proves that the two recorded outputs differ. Both modes support proof emission and verification.

The verifier snapshots the files and regenerates the entire certificate. With `--certificate`, it compares that file byte for byte before invoking Lean on fresh local output. It never evaluates a supplied proof. Appending a newline to `input.json` or changing the Safetensors header padding makes an old proof fail with exit 1 and `certificate_mismatch`. Exit 0 means the requested claim passed. Exit 1 means a semantic failure or a mismatched proof. Exit 2 covers unsupported input, I/O, build and replay errors.

### Export a rational case

Each bundle has a genuine PEFT [adapter checkpoint](https://huggingface.co/docs/peft/developer_guides/checkpoint) from `save_pretrained`, a synthetic base projection, an input and a merged projection from `merge_and_unload(safe_merge=True)`. [scripts/export.py](scripts/export.py) reads a small [Safetensors](https://github.com/safetensors/safetensors#format) subset with Python's standard library. With `--candidate`, it takes the stored candidate weights from the indicated file. Omitting the flag constructs an ideal exact merge.

```bash
work=$(mktemp -d)
python3 scripts/export.py examples/conv1d \
    --candidate examples/conv1d/peft_merged.safetensors > "$work/case.json"
lake exe lora "$work/case.json"
lake exe lora --emit-lean "$work/case.json" > "$work/LoraReplay.lean"
lake env lean "$work/LoraReplay.lean"
```

[The input guide](docs/profile.md) specifies file names, tensor keys, limits, failure codes and the replay boundary. The `lora --emit-lean` command proves a normalized claim or its negation by kernel reduction. This exporter computes the exact sample output and scale. Use the six-file verifier above for captured outputs and byte binding.

| Recorded CPU run | Layout | Rank and scale | Separate | Merged |
| --- | --- | --- | --- | --- |
| [Linear, F32](examples/linear) | out × in | 2, 3/2 | −5.5, 14.5 | −5.5, 14.5 |
| [Conv1D, F32](examples/conv1d) | in × out | 2, 3/2 | −5.5, 14.5 | −5.5, 14.5 |
| [rsLoRA, BF16](examples/rslora) | out × in | 4, 3/2 | −10, 14.5 | −10, 14.5 |
| [Linear, F16](examples/half) | out × in | 1, 1 | 6148 | 6144 |

In the last row, `W=2048`, `A=B=s=1`, `x=3` and bias is zero. Adding 1 to 2048 lands halfway between binary16 values and rounds to 2048. Multiplying by 3 gives 6144. If the adapter runs separately, its contribution is 3 and the final sum 6147 rounds to 6148. [Half.peft_trace](Lora/Rounding.lean#L71) proves the discrepancy in an integer model of finite nonnegative binary16 grid spacing with nearest-even rounding. It does not formalize every IEEE operation, device kernel, compiler or dtype conversion. The exact checker accepts [the ideal merge](examples/half/case.json) and rejects [the recorded weight](examples/half/observed.json).

## Mixed PEFT batches and simultaneous adapters

[Lean checks](Lora/Mixed.lean#L192) the row groups derived from requested and dispatched names, the intermediate values, delta matrices and five recorded outputs. Save and replay the certificates, then test a reversed merge order and a partial merge.

```bash
lake build
work=$(mktemp -d)
python3 -S scripts/verify_mixed.py examples/mixed.json --write "$work/Mixed.lean"
python3 -S scripts/verify_mixed.py examples/mixed.json --verify "$work/Mixed.lean"
python3 -S scripts/verify_mixed.py examples/mixed-reversed.json
# Both commands below return 1 and write kernel-checked counterexamples
python3 -S scripts/verify_mixed.py examples/mixed-bad.json --write "$work/Swap.lean"
python3 -S scripts/verify_mixed.py examples/mixed-partial.json --write "$work/Partial.lean"
```

[Lean](Lora/Mixed.lean#L236) recovers the request order from per-adapter groups, including `__base__` rows. For every rational input it relates the selected projection to the original low-rank factors. For the simultaneous pass it proves that the stored matrix implements the sum of the active branches in **any order**. The [partial merge](examples/mixed-partial.json) is a separate PEFT run with both adapters active and only `blue` merged. All 12 merged values change.

This [bounded L5 path](docs/mixed.md) checks one F32 Linear layer in evaluation mode, exact fixed-point observations, standard scaling and a frozen base bias. Its CLI returns 0 for acceptance, 1 for a checked failure and 2 for malformed input, replay errors or a stale certificate. The verifier binds the original JSON bytes and compiles only the regenerated proof. The optional CPU sweep compared all 729 assignments with isolated PEFT calls and found just 324 distinct output matrices.

## Reproduce and audit

`./scripts/check.sh` builds with warnings treated as errors, checks theorem dependencies, runs `leanchecker`, verifies the bundles, compares against 160 independently generated Python Fraction cases and 480 mutations, replays seven normalized certificates and verifies the four raw bundles. [Negative controls](tests/bundles.py) include two jointly altered outputs, an invisible weight change and an untrusted proof with an appended command. [Decoder comparisons](tests/words.py) cover every F16 and BF16 bit pattern and 1,084 selected F32/F64 words. The optional CPU replay additionally regenerates every PEFT recording locally. The tested environment used Linux x86-64 and CPython 3.13.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
.venv/bin/python -m pip install -r requirements-peft.txt
PYTHON=.venv/bin/python ./scripts/check.sh --peft
```

The kernel checks typed byte slices and exact arithmetic. The file pairing, header parsing, tensor selection, configuration interpretation, capture provenance and PEFT execution remain trusted. The measured profile requires a common tensor dtype and exact agreement at the recorded sample. Ordinary floating-point rounding can violate this requirement. The projection assumes evaluation mode, unchanged base bias and no adapter bias or quantization. It excludes training dropout, non-square rsLoRA ranks, DoRA, per-layer overrides, model loading and full-model equivalence. A layout or model identity declared incorrectly upstream can still describe a different, internally consistent projection.
