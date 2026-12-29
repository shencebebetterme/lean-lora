#!/usr/bin/env python3
"""Verify the actual PEFT merge and the CPU observations against the six raw files."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from export import MAX_BYTES, config, dot, dump, load_json, normalize, read, require, tensor_file, text, transpose

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/lora"
FILES = ("adapter_config.json", "input.json", "base.safetensors",
         "adapter_model.safetensors", "peft_merged.safetensors", "run.json")
RUN_KEYS = {"schema", "layer", "dtype", "input_le", "scale_f64_le", "separate_le", "merged_le"}
WIDTH = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}


def chunks(raw, dtype):
    width = WIDTH[dtype]
    require(len(raw) % width == 0, "incomplete word")
    return [list(raw[i:i + width]) for i in range(0, len(raw), width)]


def observation(run, key, dtype, size):
    s = run[key]
    require(type(s) is str and len(s) == 2 * size * WIDTH[dtype] and re.fullmatch("[0-9a-f]+", s),
            f"expected {size} little-endian {dtype} words in {key}")
    words = chunks(bytes.fromhex(s), dtype)
    values = []
    for word in words:
        raw = bytes(word)
        if dtype == "BF16":
            raw = b"\0\0" + raw
        fmt = {2: "<e", 4: "<f", 8: "<d"}[len(raw)]
        value, = struct.unpack(fmt, raw)
        require(math.isfinite(value), f"nonfinite {key}")
        values.append(Fraction(value))
    return words, values


def read_bundle(folder):
    # Always load the *stored* candidate. No result from case.json, an ideal
    # fallback or a recomputation of the separate output is used as evidence.
    case = normalize(folder, folder / "peft_merged.safetensors")
    name, _ = config(load_json(read(folder / "adapter_config.json")))
    run = load_json(read(folder / "run.json"))
    require(type(run) is dict and set(run) == RUN_KEYS and run["schema"] == "lean-lora/peft-cpu-v1",
            "expected exactly the peft-cpu-v1 observation fields")
    dtype = run["dtype"]
    require(dtype in ("F32", "F16", "BF16"), "unsupported CPU dtype")
    layer = "transformers.Conv1D" if case["fan_in_fan_out"] else "torch.nn.Linear"
    require(run["layer"] == layer, "observed layer disagrees with storage order")
    adapter, base, candidate = {}, {}, {}
    for path, slices in (("adapter_model.safetensors", adapter), ("base.safetensors", base),
                         ("peft_merged.safetensors", candidate)):
        tensor_file(folder / path, slices=slices)
        require(all(fmt == dtype for fmt, _ in slices.values()), f"dtype mismatch in {path}")

    def words(table, key):
        return chunks(table[key][1], dtype) if key in table else None

    i, o = case["in_features"], case["out_features"]
    x_words, x = observation(run, "input_le", dtype, i)
    multiplier, scale = observation(run, "scale_f64_le", "F64", 1)
    split_words, split = observation(run, "separate_le", dtype, o)
    merged_words, merged = observation(run, "merged_le", dtype, o)
    case["claimed_scale"] = str(scale[0])
    case["claimed_output"] = text(split)
    require(len(case["claimed_scale"]) <= 160 and len(dump(case)) <= MAX_BYTES,
            "normalized observation exceeds the scalar or record limit")
    payload = dict(
        a=words(adapter, f"base_model.model.{name}.lora_A.weight"),
        b=words(adapter, f"base_model.model.{name}.lora_B.weight"),
        base=words(base, name + ".weight"), baseBias=words(base, name + ".bias"),
        candidate=words(candidate, name + ".weight"), candidateBias=words(candidate, name + ".bias"),
        input=x_words, multiplier=multiplier[0], split=split_words, merged=merged_words,
    )
    return case, dtype, payload, x, merged


def run_tool(*args):
    return subprocess.run(args, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True)


def report(emit, code, **fields):
    print(json.dumps({"valid": code == 0, **fields}, separators=(",", ":")),
          file=sys.stderr if emit else sys.stdout)
    return code


def source(originals, dtype, payload, record, witness, different):
    # Each raw file is retained verbatim as hex in a separate comment block.
    # All executable literals below come from integers or a fixed allowlist.
    lines = ["import Lora.Peft"]
    for name, data in originals.items():
        lines.append(f"-- {name} ({len(data)} bytes, hex)")
        lines.extend("-- " + data[pos:pos + 64].hex() for pos in range(0, len(data), 64))
    # The original replay retains its import, named record and proof.
    lines += [record.decode(), "def captured : Lora.Peft.Payload := {", f"  format := .{dtype.lower()}"]
    for name, words in payload.items():
        if name in ("baseBias", "candidateBias"):
            literal = "none" if words is None else f"some {words}"
        else:
            literal = str(words)
        lines.append(f"  {name} := {literal}")
    lines += [
        "}",
        "set_option maxRecDepth 16384",
        "set_option maxHeartbeats 12000000",
    ]
    if witness is None:
        lines += [
            "theorem linked : Lora.Peft.check record captured = true := by decide +kernel",
            "theorem capturedMerge : Lora.Peft.Spec record captured := Lora.Peft.certified linked",
            "#print axioms capturedMerge",
        ]
    else:
        row, col = witness["out"], witness["in"]
        lines += [
            "theorem capturedCounterexample : Lora.Peft.Counterexample record captured",
            f"    ⟨{row}, by decide⟩ ⟨{col}, by decide⟩ :=",
            "  Lora.Peft.rejected (by decide +kernel) (by decide +kernel)",
            "#print axioms capturedCounterexample",
        ]
        if different:
            lines += [
                "theorem distinctOutputs : Lora.Peft.decode captured.format captured.split ≠",
                "    Lora.Peft.decode captured.format captured.merged := by decide +kernel",
                "#print axioms distinctOutputs",
            ]
    lines.append("")
    return "\n".join(lines).encode()


def verify(args, tmp):
    def fail(status, error, **info):
        return report(args.emit_lean, status, error=error, **info)

    # Snapshot once. Neither a second read of the caller's files nor an
    # external Lean file participates in the generated proof.
    originals = {name: read(args.folder / name) for name in FILES}
    for name, data in originals.items():
        (tmp / name).write_bytes(data)
    case, dtype, payload, x, merged = read_bundle(tmp)
    if text(x) != case["input"]:
        return fail(1, "input_mismatch", expected=case["input"], actual=text(x))
    record = tmp / "observed.json"
    record.write_text(dump(case))
    build = run_tool("lake", "--wfail", "build", "lora")
    if build.returncode:
        sys.stderr.buffer.write(build.stdout + build.stderr)
        return fail(2, "build_failed")
    verdict = run_tool(EXE, record)
    witness = None
    if verdict.returncode == 1:
        result = json.loads(verdict.stdout)
        if not args.counterexample or result["kind"] != "weight":
            return fail(1, result["kind"] + "_mismatch", detail=result)
        witness = result
    elif verdict.returncode:
        sys.stderr.buffer.write(verdict.stdout + verdict.stderr)
        return fail(2, "invalid_normalized_case")
    elif args.counterexample:
        return fail(1, "expected_weight_mismatch")
    rows = case["claimed_merged"]
    if case["fan_in_fan_out"]:
        rows = transpose(rows)
    actual = [dot(list(map(Fraction, row)), x) + Fraction(b)
              for row, b in zip(rows, case["bias"], strict=True)]
    if actual != merged:
        return fail(1, "merged_output_mismatch", expected=text(actual), actual=text(merged))
    emitted = run_tool(EXE, "--emit-lean", record)
    if emitted.returncode:
        sys.stderr.buffer.write(emitted.stderr)
        return fail(2, "proof_emission_failed")
    different = case["claimed_output"] != text(merged)
    fresh = source(originals, dtype, payload, emitted.stdout, witness, different)
    if args.certificate:
        with args.certificate.open("rb") as f:
            if f.read(len(fresh) + 1) != fresh:
                return fail(1, "certificate_mismatch")
    replay = tmp / "Fresh.lean"
    replay.write_bytes(fresh)
    result = run_tool("lake", "env", "lean", "-DwarningAsError=true", replay)
    theorem = "capturedCounterexample" if args.counterexample else "capturedMerge"
    if result.returncode or theorem.encode() not in result.stdout:
        sys.stderr.buffer.write(result.stdout + result.stderr)
        return fail(2, "kernel_replay_failed")
    if args.emit_lean:
        sys.stdout.buffer.write(fresh)
        return 0
    if witness is not None:
        return report(False, 0, theorem=theorem, detail=witness, split=case["claimed_output"],
                      merged=text(merged), certificate_matched=args.certificate is not None)
    return report(False, 0, theorem=theorem, scale=case["claimed_scale"],
                  output=case["claimed_output"], certificate_matched=args.certificate is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit-lean", action="store_true")
    mode.add_argument("--certificate", type=Path, metavar="REPLAY.lean")
    parser.add_argument("--counterexample", action="store_true",
                        help="require a bad coefficient and certify a distinguishing basis input")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            return verify(args, Path(tmp).resolve())
    except (OSError, ValueError, RecursionError) as exc:
        return report(args.emit_lean, 2, error="input_or_io", detail=str(exc))


if __name__ == "__main__":
    sys.exit(main())
