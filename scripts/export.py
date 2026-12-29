#!/usr/bin/env python3
"""Normalize one tiny PEFT projection bundle to the rational lean-lora/v1 profile."""

import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import struct
import sys

MAX_BYTES = 1 << 20
MAX_DIM = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, f"duplicate key {k!r}")
        out[k] = v
    return out


def read(path):
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    require(len(data) <= MAX_BYTES, f"{path.name} exceeds 1 MiB")
    return data


def load_json(data):
    def nonfinite(s):
        raise ValueError(f"nonfinite number {s}")

    # A tiny nonzero dropout (for example 1e-900) must not underflow
    # to an accepted zero during validation.
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=nonfinite,
                          parse_float=Decimal)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal literal") from exc


def check_dim(n):
    return type(n) is int and 1 <= n <= MAX_DIM


def tensor_file(path, *, slices=None):
    """Read only dense, nonempty, finite F16/BF16/F32 vectors and matrices."""
    data = read(path)
    require(len(data) >= 10, "truncated safetensors")
    size = int.from_bytes(data[:8], "little")
    require(2 <= size <= len(data) - 8 and data[8] == ord("{"), "invalid header length or prefix")
    header = load_json(data[8:8 + size])
    require(type(header) is dict, "invalid safetensors header")
    meta = header.pop("__metadata__", {})
    require(type(meta) is dict and all(type(v) is str for v in meta.values()), "invalid metadata")
    buf = data[8 + size:]
    tensors = {}
    spans = []
    for key, entry in header.items():
        require(type(entry) is dict and set(entry) == {"shape", "dtype", "data_offsets"},
                "invalid tensor record")
        shape, dtype, offsets = entry["shape"], entry["dtype"], entry["data_offsets"]
        require(type(shape) is list and len(shape) in (1, 2) and all(map(check_dim, shape)),
                f"unsupported shape for {key}")
        require(dtype in ("F16", "BF16", "F32"), "unsupported dtype")
        require(type(offsets) is list and len(offsets) == 2 and
                all(type(x) is int for x in offsets), "bad offsets")
        lo, hi = offsets
        width = 4 if dtype == "F32" else 2
        require(0 <= lo < hi <= len(buf) and hi - lo == width * math.prod(shape),
                "bad tensor size or offsets")
        spans.append((lo, hi))
        if slices is not None:
            slices[key] = (dtype, buf[lo:hi])
        values = []
        for pos in range(lo, hi, width):
            chunk = buf[pos:pos + width]
            if dtype == "BF16":
                chunk = b"\0\0" + chunk
            (value,) = struct.unpack("<e" if dtype == "F16" else "<f", chunk)
            require(math.isfinite(value), "nonfinite tensor entry")
            values.append(Fraction(value))
        tensors[key] = values if len(shape) == 1 else [
            values[j:j + shape[1]] for j in range(0, len(values), shape[1])]
    end = 0
    for lo, hi in sorted(spans):
        require(lo == end, "overlap or gap in safetensors data")
        end = hi
    require(end == len(buf), "trailing bytes in safetensors data")
    return tensors


# PEFT 0.22.0 writes these fields even in a plain one-layer LoRA checkpoint.
DEFAULTS = {
    "alora_invocation_tokens": None, "alpha_pattern": {}, "arrow_config": None,
    "astra_config": None, "bias": "none", "corda_config": None,
    "ensure_weight_tying": False, "eva_config": None, "exclude_modules": None,
    "init_lora_weights": True, "kasa_config": None, "layer_replication": None,
    "layers_pattern": None, "layers_to_transform": None, "loftq_config": {},
    "lora_bias": False, "lora_ga_config": None, "megatron_config": None,
    "megatron_core": "megatron.core", "modules_to_save": None, "monteclora_config": None,
    "peft_version": "0.22.0", "qalora_group_size": 16, "rank_pattern": {},
    "target_parameters": None, "trainable_token_indices": None, "use_bdlora": None,
    "use_dora": False, "use_qalora": False, "velora_config": None,
}
METADATA = {"auto_mapping", "base_model_name_or_path", "revision", "task_type"}
CORE = {"fan_in_fan_out", "inference_mode", "lora_alpha", "lora_dropout", "peft_type",
        "r", "target_modules", "use_rslora"}


def config(cfg):
    require(type(cfg) is dict and CORE <= set(cfg), "missing config fields")
    require(set(cfg) <= CORE | METADATA | DEFAULTS.keys(), "unknown config fields")
    for k, default in DEFAULTS.items():
        v = cfg.get(k, default)
        require(type(v) is type(default) and v == default, f"unsupported setting for {k}")
    require(cfg["peft_type"] == "LORA" and cfg["inference_mode"] is True, "expected LoRA inference")
    require(type(cfg["lora_dropout"]) in (int, float, Decimal) and cfg["lora_dropout"] == 0,
            "nonzero dropout unsupported")
    require(type(cfg["use_rslora"]) is bool and type(cfg["fan_in_fan_out"]) is bool,
            "expected Boolean layout and scaling flags")
    targets = cfg["target_modules"]
    require(type(targets) is list and len(targets) == 1 and type(targets[0]) is str
            and re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", targets[0]),
            "expected one explicit target module")
    rank, alpha = cfg["r"], cfg["lora_alpha"]
    require(check_dim(rank) and type(alpha) is int and abs(alpha) < 2**31, "invalid rank or alpha")
    den = math.isqrt(rank) if cfg["use_rslora"] else rank
    require(not cfg["use_rslora"] or den * den == rank, "rsLoRA needs a positive square rank")
    return targets[0], Fraction(alpha, den)


def shape(mat):
    require(type(mat[0]) is list, "expected matrix")
    return len(mat), len(mat[0])


def transpose(mat):
    return [list(col) for col in zip(*mat, strict=True)]


def dot(row, col):
    return sum(a * b for a, b in zip(row, col, strict=True))


def text(values):
    output = []
    for v in values:
        if type(v) is list:
            output.append(text(v))
        else:
            s = str(v)
            require(len(s) <= 160, "normalized rational exceeds 160 bytes")
            output.append(s)
    return output


def projection(path, name, o, i, fan):
    values = tensor_file(path)
    wk, bk = name + ".weight", name + ".bias"
    require(set(values) in ({wk}, {wk, bk}), f"unexpected tensors in {path.name}")
    w = values[wk]
    bias = values.get(bk, [Fraction(0)] * o)
    require(shape(w) == ((i, o) if fan else (o, i)), "projection layout mismatch")
    require(len(bias) == o and type(bias[0]) is not list, "invalid bias shape")
    return w, bias


def normalize(folder, candidate=None):
    cfg = load_json(read(folder / "adapter_config.json"))
    name, scale = config(cfg)
    rank, fan = cfg["r"], cfg["fan_in_fan_out"]
    tensors = tensor_file(folder / "adapter_model.safetensors")
    key = "base_model.model." + name
    ak, bk = key + ".lora_A.weight", key + ".lora_B.weight"
    require(set(tensors) == {ak, bk}, "expected exactly one A/B pair with PEFT checkpoint keys")
    a, b = tensors[ak], tensors[bk]
    ar, i = shape(a)
    o, br = shape(b)
    require(ar == br == rank, "factor rank mismatch")
    base, bias = projection(folder / "base.safetensors", name, o, i, fan)
    raw = load_json(read(folder / "input.json"))
    require(type(raw) is list and len(raw) == i and
            all(type(v) is int and abs(v) < 2**31 for v in raw), "expected integer input vector")
    x = list(map(Fraction, raw))
    w = transpose(base) if fan else base
    low = [dot(row, x) for row in a]
    y = [dot(w[p], x) + bias[p] + scale * dot(b[p], low) for p in range(o)]
    if candidate is None:
        columns = transpose(a)
        merged = [[w[p][q] + scale * dot(b[p], columns[q]) for q in range(i)] for p in range(o)]
        if fan:
            merged = transpose(merged)
    else:
        merged, new_bias = projection(candidate, name, o, i, fan)
        require(new_bias == bias, "candidate changed the frozen bias")
    out = {
        "schema": "lean-lora/v1", "in_features": i, "out_features": o, "r": rank,
        "lora_alpha": str(cfg["lora_alpha"]), "fan_in_fan_out": fan,
        "use_rslora": cfg["use_rslora"], "lora_A": text(a), "lora_B": text(b),
        "base": text(base), "bias": text(bias), "input": text(x),
        "claimed_scale": str(scale), "claimed_merged": text(merged), "claimed_output": text(y),
    }
    require(len(dump(out)) <= MAX_BYTES, "normalized case exceeds 1 MiB")
    return out


def dump(case):
    return json.dumps(case, indent=2, sort_keys=True) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--candidate", type=Path, help="check a merged safetensors projection")
    args = parser.parse_args()
    try:
        sys.stdout.write(dump(normalize(args.folder, args.candidate)))
    except (OSError, ValueError, RecursionError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
