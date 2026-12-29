# lean-lora

[简体中文](README.zh-CN.md) · [Project directory](https://github.com/shencebebetterme/lean-portfolio) · [Merge proof](Lora/Merge.lean#L112) · [PEFT recordings](examples/peft.json) · [Counterexample](examples/half/observed.json)

**Does a merged LoRA projection preserve every output?** In exact rational arithmetic, Lean proves that comparing all merged coefficients is both necessary and sufficient. On a real CPU half-precision projection the same input gives **6148** before merging and **6144** after merging. The exact result is **6147**.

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

## What the proof covers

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

## Check PEFT files

Each bundle has a genuine PEFT [adapter checkpoint](https://huggingface.co/docs/peft/developer_guides/checkpoint) from `save_pretrained`, a synthetic base projection, an input and a merged projection from `merge_and_unload(safe_merge=True)`. [scripts/export.py](scripts/export.py) reads a small [Safetensors](https://github.com/safetensors/safetensors#format) subset with Python's standard library. With `--candidate`, it takes the stored candidate weights from the indicated file. Omitting the flag constructs an ideal exact merge.

```bash
work=$(mktemp -d)
python3 scripts/export.py examples/conv1d \
    --candidate examples/conv1d/peft_merged.safetensors > "$work/case.json"
lake exe lora "$work/case.json"
lake exe lora --emit-lean "$work/case.json" > "$work/LoraReplay.lean"
lake env lean "$work/LoraReplay.lean"
```

[The input guide](docs/profile.md) specifies file names, tensor keys, limits, failure codes and the replay boundary. Each emitted file proves the normalized claim or its negation by kernel reduction. Inspect its numeric record when verifying a translation from original bytes.

| Recorded CPU run | Layout | Rank and scale | Separate | Merged |
| --- | --- | --- | --- | --- |
| [Linear, F32](examples/linear) | out × in | 2, 3/2 | −5.5, 14.5 | −5.5, 14.5 |
| [Conv1D, F32](examples/conv1d) | in × out | 2, 3/2 | −5.5, 14.5 | −5.5, 14.5 |
| [rsLoRA, BF16](examples/rslora) | out × in | 4, 3/2 | −10, 14.5 | −10, 14.5 |
| [Linear, F16](examples/half) | out × in | 1, 1 | 6148 | 6144 |

In the last row, `W=2048`, `A=B=s=1`, `x=3` and bias is zero. Adding 1 to 2048 lands halfway between binary16 values and rounds to 2048. Multiplying by 3 gives 6144. If the adapter runs separately, its contribution is 3 and the final sum 6147 rounds to 6148. [Half.peft_trace](Lora/Rounding.lean#L71) proves the discrepancy in an integer model of finite nonnegative binary16 grid spacing with nearest-even rounding. It does not formalize every IEEE operation, device kernel, compiler or dtype conversion. The exact checker accepts [the ideal merge](examples/half/case.json) and rejects [the recorded weight](examples/half/observed.json).

## Reproduce and audit

`./scripts/check.sh` builds with warnings treated as errors, checks theorem dependencies, runs `leanchecker`, verifies the bundles, compares against 160 independently generated Python Fraction cases and 480 mutations, replays seven Lean certificates, and checks rejection of a tampered proof. The optional CPU replay additionally regenerates every PEFT recording locally. The tested environment used Linux x86-64 and CPython 3.13.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
.venv/bin/python -m pip install -r requirements-peft.txt
PYTHON=.venv/bin/python ./scripts/check.sh --peft
```

The formal guarantee starts with the typed record. File decoding, the exporter, certificate generation, PEFT and the numerical execution are tested separately. The projection assumes evaluation mode, unchanged base bias and no adapter bias or quantization. It excludes training dropout, non-square rsLoRA ranks, DoRA, per-layer overrides, model loading and full-model equivalence. A layout or model identity declared incorrectly upstream can still describe a different, internally consistent projection.
