#!/usr/bin/env python3
"""Verify a PEFT mixed-batch and multi-adapter CPU capture after lake build."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from export import dot, require, unique

ROOT = Path(__file__).resolve().parents[1]
BASE = "__base__"
LIMIT = 65536
HEADER = {"schema": "lean-lora/mixed-cpu-v1", "device": "cpu", "dtype": "F32",
          "layer": "torch.nn.Linear", "torch": "2.16.0+cpu", "peft": "0.22.0", "transformers": "5.27.1"}
FIELDS = {"units", "base", "bias", "adapters", "inputs", "requested", "dispatched", "mixed",
          "isolated", "active", "stacked", "disabled", "merge_order", "merged_weight", "merged_bias", "merged"}
ENTRY = {"name", "rank", "alpha", "scale", "a", "b", "delta", "gather", "hidden", "response"}


def length(xs, lo, hi):
    require(type(xs) is list and lo <= len(xs) <= hi, f"expected list length in [{lo}, {hi}]")
    return len(xs)


def integer(x, lo=-(2**20), hi=2**20):
    require(type(x) is int and lo <= x <= hi, f"expected integer in [{lo}, {hi}]")
    return x


def parse(raw):
    def invalid(_):
        raise ValueError("only integer literals are supported")

    require(len(raw) <= LIMIT, "mixed capture exceeds 64 KiB")
    t = json.loads(raw.decode(), object_pairs_hook=unique, parse_float=invalid, parse_constant=invalid)
    require(type(t) is dict and set(t) == FIELDS | HEADER.keys(), "wrong capture fields")
    require(all(t[k] == v for k, v in HEADER.items()), "unsupported mixed capture profile")
    units = integer(t["units"], 1, 256)
    require(units & (units - 1) == 0, "units must be a power of two")

    def scalar(x):
        return Fraction(integer(x), units)

    def vector(xs, n):
        length(xs, n, n)
        return [scalar(v) for v in xs]

    def matrix(xs, m, n):
        length(xs, m, m)
        return [vector(v, n) for v in xs]

    o = length(t["base"], 1, 4)
    i = length(t["base"][0], 1, 4)
    m = length(t["inputs"], 1, 8)
    n = length(t["adapters"], 1, 4)
    t["inputs"] = matrix(t["inputs"], m, i)
    for key in ["base", "merged_weight"]:
        t[key] = matrix(t[key], o, i)
    for key in ["bias", "merged_bias"]:
        t[key] = vector(t[key], o)
    for key in ["mixed", "isolated", "stacked", "disabled", "merged"]:
        t[key] = matrix(t[key], m, o)
    names = set()
    for entry in t["adapters"]:
        require(type(entry) is dict and set(entry) == ENTRY, "wrong adapter fields")
        name = entry["name"]
        require(type(name) is str and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", name)
                and name not in names, "invalid or duplicate adapter name")
        names.add(name)
        r = integer(entry["rank"], 1, 4)
        integer(entry["alpha"])
        entry["scale"] = scalar(entry["scale"])
        entry["a"] = matrix(entry["a"], r, i)
        entry["b"] = matrix(entry["b"], o, r)
        entry["delta"] = matrix(entry["delta"], o, i)
        rows = length(entry["gather"], 0, m)
        for key, width in [("gather", i), ("hidden", r), ("response", o)]:
            entry[key] = matrix(entry[key], rows, width)
    for key in ["requested", "dispatched", "active", "merge_order"]:
        mixed = key in ("requested", "dispatched")
        length(t[key], m if mixed else 1, m if mixed else n)
        require(all(type(a) is str and (a in names or (mixed and a == BASE)) for a in t[key]),
                f"unknown adapter in {key}")
    return t


def linear(matrix, x):
    return [dot(row, x) for row in matrix]


def plus(x, y):
    return [a + b for a, b in zip(x, y, strict=True)]


def project(t, names, x):
    """Independent low-rank evaluation. Never form the candidate weight matrix."""
    result = plus(linear(t["base"], x), t["bias"])
    bank = {e["name"]: e for e in t["adapters"]}
    for name in names:
        if name != BASE:
            e = bank[name]
            scale = Fraction(e["alpha"], e["rank"])
            result = plus(result, [scale * y for y in linear(e["b"], linear(e["a"], x))])
    return result


def probe(t):
    """Find a concrete input refuting one of the two universal conclusions."""
    bank = {e["name"]: e for e in t["adapters"]}
    i = len(t["base"][0])
    for q in range(i):
        x = [int(k == q) for k in range(i)]
        for row, (want, seen) in enumerate(zip(t["requested"], t["dispatched"], strict=True)):
            actual = project(t, [], x)
            if seen != BASE:
                actual = plus(actual, linear(bank[seen]["delta"], x))
            for p, y in enumerate(project(t, [want], x)):
                if actual[p] != y:
                    return dict(path="mixed", row=row, basis=q, output=p,
                                expected=str(y), actual=str(actual[p]))
        actual = plus(linear(t["merged_weight"], x), t["merged_bias"])
        for p, y in enumerate(project(t, t["active"], x)):
            if actual[p] != y:
                return dict(path="merge", basis=q, output=p, expected=str(y), actual=str(actual[p]))
    # A changed bias can cancel a changed coefficient on every basis
    # vector. Zero isolates the bias even in that case.
    for p, expected in enumerate(t["bias"]):
        if t["merged_bias"][p] != expected:
            return dict(path="merge", basis=None, output=p,
                        expected=str(expected), actual=str(t["merged_bias"][p]))
    return None


def compare(t):
    """Give human diagnostics. Lean independently checks every accept or reject verdict."""
    bank = {e["name"]: e for e in t["adapters"]}
    faults = []
    checks = 0

    def point(kind, index, actual, expected):
        nonlocal checks
        checks += 1
        if actual != expected:
            faults.append(dict(error=f"{kind} mismatch", at=index,
                               expected=str(expected), actual=str(actual)))

    def vector(kind, row, actual, expected):
        for p, (a, b) in enumerate(zip(actual, expected, strict=True)):
            point(kind, [row, p], a, b)

    for row, name in enumerate(t["requested"]):
        point("routing", row, t["dispatched"][row], name)
    route_count = len(faults)
    active = t["active"]
    point("duplicate active adapter", "active", len(active), len(set(active)))
    point("merge order", "merge_order", sorted(t["merge_order"]), sorted(active))
    for name, e in bank.items():
        scale = Fraction(e["alpha"], e["rank"])
        point("multiplier", name, e["scale"], scale)
        for p, b in enumerate(e["b"]):
            expected = [scale * dot(b, col) for col in zip(*e["a"], strict=True)]
            vector("delta", [name, p], e["delta"][p], expected)
        xs = [x for x, key in zip(t["inputs"], t["dispatched"], strict=True) if key == name]
        point("hook row count", name, len(e["gather"]), len(xs))
        for j, x in enumerate(xs[:len(e["gather"])]):
            hidden = linear(e["a"], x)
            vector("gather", [name, j], e["gather"][j], x)
            vector("hidden", [name, j], e["hidden"][j], hidden)
            vector("response", [name, j], e["response"][j], linear(e["b"], hidden))
    for p, row in enumerate(t["base"]):
        for name in t["merge_order"]:
            row = plus(row, bank[name]["delta"][p])
        vector("merged coefficient", p, t["merged_weight"][p], row)
    vector("merged bias", 0, t["merged_bias"], t["bias"])
    start = len(faults)
    for row, x in enumerate(t["inputs"]):
        requested = project(t, [t["requested"][row]], x)
        stacked = project(t, active, x)
        for key in ["mixed", "isolated"]:
            vector(key, row, t[key][row], requested)
        vector("disabled", row, t["disabled"][row], project(t, [], x))
        for key in ["stacked", "merged"]:
            vector(key, row, t[key][row], stacked)
    return dict(accepted=not faults, adapters=len(bank), active=len(active), rows=len(t["inputs"]),
                base_rows=t["requested"].count(BASE), route_mismatches=route_count,
                outputs=5 * len(t["inputs"]) * len(t["base"]), output_mismatches=len(faults) - start,
                checks=checks, differences=len(faults), first=faults[0] if faults else None,
                probe=probe(t) if faults else None)


def rat(value):
    return f"mkRat ({value.numerator}) {value.denominator}"


def series(values, render, prefix=""):
    return prefix + "[" + ", ".join(render(value) for value in values) + "]"


def vec(values):
    return series(values, rat, "#v")


def mat(xs):
    return "matOf " + series(xs, vec, "#v")


def hooks(xs):
    return series(xs, lambda row: series(row, rat))


def entry(e):
    return f"""{{ name := {json.dumps(e["name"])}
        rank := {e["rank"]}
        factors := {{
          a := {mat(e["a"])}
          b := {mat(e["b"])}
          alpha := {e["alpha"]}
          rule := .standard (by decide) }}
        multiplier := {rat(e["scale"])}
        delta := {mat(e["delta"])}
        gather := {hooks(e["gather"])}
        hidden := {hooks(e["hidden"])}
        response := {hooks(e["response"])} }}"""


def rejection(t, witness):
    result = "theorem rejected : ¬ Matches sample := by decide +kernel"
    if t["requested"] != t["dispatched"] and t["mixed"] == t["isolated"]:
        result += "\ntheorem matchesIsolated : sample.mixed = sample.isolated := rfl"
    if all(a != b for row, other in zip(t["merged"], t["stacked"], strict=True)
           for a, b in zip(row, other, strict=True)):
        result += ("\ntheorem allMergedDiffer : ∀ r p, sample.merged r p ≠ sample.stacked r p :="
                   " by decide +kernel")
    if not witness:
        return result
    p, q = witness["output"], witness["basis"]
    x = f"(basis {q})" if q is not None else "(fun _ => 0)"
    changed = "changedBasis" if q is not None else "changedBias"
    if witness["path"] == "mixed":
        row = witness["row"]
        lhs = f"project (assemble sample (grouped sample.dispatched {row})) sample.bias"
        rhs = f"selected sample (sample.requested {row})"
        apply = f"h.1 {row} {x}"
    else:
        lhs = "project sample.mergedWeight sample.mergedBias"
        rhs = "compose sample sample.active"
        apply = f"h.2.1 sample.active (.refl _) {x}"
    return result + f"""
theorem probeValues :
    {lhs} {x} {p} = {rat(Fraction(witness["actual"]))} ∧
    {rhs} {x} {p} = {rat(Fraction(witness["expected"]))} := by decide +kernel
theorem {changed} :
    {lhs} {x} {p} ≠
      {rhs} {x} {p} := by decide +kernel
theorem counterexample : ¬ Spec sample := by
  intro h
  exact {changed} (congrFun ({apply}) {p})"""


def certificate(raw):
    t = parse(raw)
    report = compare(t)
    names = [e["name"] for e in t["adapters"]]

    def key(name):
        return f"⟨{names.index(name)}, by decide⟩"

    def route(name):
        return "none" if name == BASE else "some " + key(name)

    proof = ("theorem checked : Matches sample := by decide +kernel\n"
             "theorem conclusion : Spec sample := Lora.Mixed.sound checked"
             if report["accepted"] else rejection(t, report["probe"]))
    bank = ",\n      ".join(entry(e) for e in t["adapters"])
    # Values come only from checked integers, allowlisted identifiers and
    # quoted, restricted ASCII names. No path or supplied Lean source is used.
    source = f"""import Lora.Mixed
-- input-sha256 {hashlib.sha256(raw).hexdigest()}
namespace Observed
open Lora Lora.Mixed
set_option maxRecDepth 32768
set_option maxHeartbeats 20000000

def sample : Record {len(names)} {len(t["inputs"])} {len(t["base"])} {len(t["base"][0])} := {{
  base := {mat(t["base"])}
  bias := vecOf {vec(t["bias"])}
  bank := Vector.get #v[
      {bank}]
  inputs := {mat(t["inputs"])}
  requested := Vector.get {series(t["requested"], route, "#v")}
  dispatched := Vector.get {series(t["dispatched"], route, "#v")}
  requestNames := Vector.get #v{json.dumps(t["requested"])}
  dispatchNames := Vector.get #v{json.dumps(t["dispatched"])}
  mixed := {mat(t["mixed"])}
  isolated := {mat(t["isolated"])}
  disabled := {mat(t["disabled"])}
  active := {series(t["active"], key)}
  stacked := {mat(t["stacked"])}
  mergeOrder := {series(t["merge_order"], key)}
  activeNames := {json.dumps(t["active"])}
  mergeNames := {json.dumps(t["merge_order"])}
  mergedWeight := {mat(t["merged_weight"])}
  mergedBias := vecOf {vec(t["merged_bias"])}
  merged := {mat(t["merged"])}
}}

{proof}
end Observed
"""
    return source.encode(), report


def replay(args):
    with args.input.open("rb") as stream:
        source, report = certificate(stream.read(LIMIT + 1))
    if args.verify:
        with args.verify.open("rb") as stream:
            require(stream.read(len(source) + 1) == source, "certificate mismatch")
    with TemporaryDirectory() as tmp:
        path = Path(tmp).resolve() / "Fresh.lean"
        path.write_bytes(source)
        result = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", path],
                                cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        if result.returncode:
            sys.stderr.buffer.write(result.stdout + result.stderr)
            raise ValueError("kernel replay failed (run lake build first)")
    if args.write:
        with args.write.open("xb") as stream:
            stream.write(source)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["accepted"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, metavar="FRESH.lean")
    mode.add_argument("--verify", type=Path, metavar="PROOF.lean")
    args = parser.parse_args()
    try:
        return replay(args)
    except (ValueError, OSError, RecursionError, subprocess.TimeoutExpired) as exc:
        print(json.dumps(dict(accepted=False, error=str(exc)), sort_keys=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
