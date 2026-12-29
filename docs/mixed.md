# Mixed batches and simultaneous adapters

[English README](../README.md) · [中文说明](mixed.zh-CN.md) · [Lean library](../Lora/Mixed.lean) · [CPU capture](../scripts/capture_mixed.py) · [Offline verifier](../scripts/verify_mixed.py)

## Two ways of using the same bank

PEFT can route each row to one named adapter or the base. It can also activate several adapters together for an entire batch. The two modes have different semantics. In the second mode each pair acts on the original input. The base bias is added once.

```text
base(x)     = W x + b
branchₖ(x)  = (αₖ / rₖ) Bₖ (Aₖ x)
request(x)  = base(x)                       for __base__
            = base(x) + branchₖ(x)          for adapter k
stack(S, x) = base(x) + Σₖ∈S branchₖ(x)
```

The example uses a biased 3-to-2 CPU Linear layer and two ordinary LoRA adapters. Amber has rank 1 and scale 2. Blue has rank 2 and scale 3/2. The capture reads the installed factors, scaling and `get_delta_weight` results. It records five output matrices with six rows each.

| Field | Operation |
| --- | --- |
| `isolated` | Run each original request separately using `set_adapter` or `disable_adapter`. |
| `mixed` | Call the model with `adapter_names`. A hook on the PEFT layer records the names that actually arrive. Hooks on A and B record the gathered rows, intermediate activations and unscaled responses. |
| `stacked` | Call `model.base_model.set_adapter(active)` and run the whole batch without a per-row override. |
| `disabled` | Run the same batch inside `model.disable_adapter()`. |
| `merged` | Run after `model.base_model.merge_adapter(..., safe_merge=True)`. Read the layer's merged names, physical weight and bias. |

## What the CPU recorded

| Recording | Result | What changed |
| --- | --- | --- |
| [Full merge](../examples/mixed.json) | 118 checks pass | Two base rows, two rows per adapter. Merge blue then amber while the active list is amber then blue. |
| [Reversed order](../examples/mixed-reversed.json) | 118 checks pass | Reverse both lists and change the requested adapter at rows 3 and 4. At row 3 the first output goes from −7/2 to 11/2. The active-stack weights and outputs stay equal. |
| [Swapped requests](../examples/mixed-bad.json) | 2 routing faults, 0 output differences | The caller injects the wrong names at rows 0 and 1. Only `dispatched` changes in the JSON. This is a controlled caller fault. |
| [Partial merge](../examples/mixed-partial.json) | 1 incomplete merge and 12 differing outputs | Both adapters remain active. Only blue is merged. PEFT 0.22.0 uses the merged weight alone on this call. |

The [PEFT mixed pass](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L955-L994) groups by name. The repeated input `[7,4,0]` maps to the same update `[6,12]` under both adapters. Swapping the two names preserves even the values seen by each hook. The request identities still differ. The certificate proves that the first output for `[1,0,0]` would be 3/2 instead of 7/2. The CPU sweep independently checks those values.

The [partial merge is supported by PEFT](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/tuners_utils.py#L1385-L1418). Our contract requires preservation of the *whole* active stack. It therefore rejects this observation. A caller intending to keep only blue would supply a different active list and corresponding reference run.

## Proof and replay

1. [Labels](../Lora/Mixed.lean#L52) checks the translation from strings to finite keys. The verifier compares each adapter's ordered row indices. [The grouping proof](../Lora/Mixed.lean#L75) recovers the original selection, including base slots. Any duplicate-free traversal works if it visits every selected key.
2. [Coefficient checks](../Lora/Mixed.lean#L143) compare every observed delta to the product of that adapter's own B and A. [The composition proof](../Lora/Mixed.lean#L152) uses matrix associativity on vectors and exact addition. Multiplying a sum of B factors by a sum of A factors can introduce cross terms. The verifier tests such a corruption even when the two claimed outputs agree.
3. [Matches](../Lora/Mixed.lean#L192) checks the hook arrays, ordered groups, active and merged identities, coefficients, fixed bias and five observed matrices. [Soundness](../Lora/Mixed.lean#L236) derives both projection laws for every rational input, including every permutation of the active list. It also relates the five measurements to the corresponding reference at the recorded inputs.

Run from the repository root with Lean 4.35.0 and Python 3.10+.

```bash
lake build
work=$(mktemp -d)
python3 -S scripts/verify_mixed.py examples/mixed.json --write "$work/Mixed.lean"
python3 -S scripts/verify_mixed.py examples/mixed.json --verify "$work/Mixed.lean"
# A checked refusal returns 1 on both commands
python3 -S scripts/verify_mixed.py examples/mixed-bad.json --write "$work/Swap.lean"
python3 -S scripts/verify_mixed.py examples/mixed-bad.json --verify "$work/Swap.lean"
```

All modes emit a JSON report. Exit 0 means accepted. Exit 1 means a well-formed trace failed a semantic check. Exit 2 covers malformed input, I/O and replay errors, or `certificate mismatch`. Use a fresh path for `--write`. Omitting both flags replays the proof without saving it.

The source includes a SHA-256 digest of the complete original JSON plus typed data. Moving a file is harmless. Even appending an LF invalidates the old proof. The verifier compares a supplied candidate to the regenerated source **before** running Lean with `--trust=0` on the fresh source. Lean checks the typed claim. Python checks the digest and the translation from JSON. A rejection proves `¬ Matches`. When the verifier finds a distinguishing input it additionally proves exact output values and `¬ Spec`.

## Input profile

Start with [mixed.json](../examples/mixed.json). The version, device, layer, dtype and schema fields identify the pinned CPU profile. The parser accepts UTF-8 JSON up to 64 KiB with exactly the listed fields and no duplicate keys. Each tensor value and each `scale` is an integer numerator with magnitude at most 2²⁰. Divide by `units`, a power of two from 1 to 256. Ranks and integer `alpha` are unscaled. The absolute alpha limit is also 2²⁰.

| Field | Shape or restriction |
| --- | --- |
| `inputs`, `base`, `merged_weight` | 1–8 input rows. Input and output widths 1–4. Weight matrices use output × input order. |
| `bias`, `merged_bias` | One scalar per output coordinate. |
| `adapters` | 1–4 entries. Unique names matching `[A-Za-z][A-Za-z0-9_-]{0,31}`. Each entry has rank 1–4, `a` of shape rank × input, `b` of shape output × rank and `delta` of shape output × input. |
| `gather`, `hidden`, `response` | Within each adapter, one row per dispatched input in batch order. Widths are input, rank and output respectively. Unused adapters have three empty lists. |
| `requested`, `dispatched` | One adapter name or `__base__` per input row. |
| `active`, `merge_order` | Nonempty lists of known adapter names, each at most the bank size. Acceptance requires distinct active names and a permutation containing exactly those names. |
| Five output fields above | One row per input, with one value per output coordinate. |

## Recapture and limits

On Linux x86-64 with CPython 3.13 the following recreates all four records. It requires no downloaded model or dataset.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
.venv/bin/python -m pip install -r requirements-peft.txt
work=$(mktemp -d)
.venv/bin/python scripts/capture_mixed.py --out "$work/cpu"
for file in "$work"/cpu/*.json; do cmp "$file" "examples/$(basename "$file")"; done
```

Without `--out`, the capture compares all four files directly. Each recapture also runs all 3⁶ assignments through PEFT, including all-base and single-adapter batches. All 729 outputs matched the isolated calls, yet just 324 different output matrices occurred. This sweep tests PEFT. The four JSON records are the separately certified observations.

The [offline tests](../tests/mixed.py) also compare 64 independently constructed integer cases and perturb 151 individual scalars in the successful trace on the host. They replay representative sizes, source edits and domain faults through the CLI. To check all 215 generated claims with the Lean kernel, run the following after `lake build`.

```bash
LORA_FULL_KERNEL=1 python3 -S tests/mixed.py Mixed.test_arbitrary_inputs_and_mutations
```

Trust the original request list, layer identity, capture hooks, fixed-point export, parser and issuer. The export rejects values off the specified grid. Exact rational laws cover this one evaluation-mode projection with standard scaling and no dropout or adapter bias. They give no rounding guarantee for other F32 inputs, GPU kernels, quantization or full models. For other storage layouts and single-adapter rounding evidence see the [six-file profile](profile.md).
