"""Independent exact checks. Use only the standard library and the built CLI."""

from copy import deepcopy
from fractions import Fraction
import json
from math import isqrt
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".lake/build/bin/lora"
EX = ROOT / "examples"
EXPORT = [sys.executable, ROOT / "scripts/export.py"]


def run(command, *args, data=None):
    return subprocess.run([*command, *args], input=data, capture_output=True, text=True, timeout=60)


def oracle(rng, fan, rs, rank, i, o):
    """Compute separate outputs, then reconstruct coefficients via unit inputs."""
    def sample():
        return Fraction(rng.randint(-10, 10), rng.randint(1, 7))

    def matrix(rows, cols):
        return [[sample() for _ in range(cols)] for _ in range(rows)]

    def act(m, x):
        return [sum(a * b for a, b in zip(row, x, strict=True)) for row in m]

    def stored(m):
        return [[str(value) for value in row] for row in (zip(*m, strict=True) if fan else m)]

    a, b, w = matrix(rank, i), matrix(o, rank), matrix(o, i)
    alpha = sample()
    scale = alpha / (isqrt(rank) if rs else rank)
    x, bias = [sample() for _ in range(i)], [sample() for _ in range(o)]

    def separate(v):
        update = act(b, act(a, v))
        return [base + q + scale * delta for base, q, delta in zip(act(w, v), bias, update, strict=True)]

    columns = [separate([int(j == k) for j in range(i)]) for k in range(i)]
    merged = [[columns[q][p] - bias[p] for q in range(i)] for p in range(o)]
    return {
        "schema": "lean-lora/v1", "out_features": o, "in_features": i, "r": rank,
        "use_rslora": rs, "fan_in_fan_out": fan, "lora_alpha": str(alpha),
        "base": stored(w), "bias": list(map(str, bias)), "input": list(map(str, x)),
        "lora_A": [list(map(str, row)) for row in a],
        "lora_B": [list(map(str, row)) for row in b],
        "claimed_scale": str(scale), "claimed_merged": stored(merged),
        "claimed_output": list(map(str, separate(x))),
    }


class Cases(unittest.TestCase):
    def invoke(self, *args, status=0):
        proc = run([CLI], *args)
        self.assertEqual(proc.returncode, status, (proc.stdout, proc.stderr))
        return json.loads(proc.stdout)

    def test_captures(self):
        trace = json.loads((EX / "peft.json").read_bytes())
        self.assertEqual(trace["peft"], "0.22.0")
        for name in ("linear", "conv1d", "rslora", "half"):
            with self.subTest(projection=name):
                folder = EX / name
                ideal = run(EXPORT, folder)
                self.assertEqual(ideal.returncode, 0, ideal.stderr)
                self.assertEqual(ideal.stdout, (folder / "case.json").read_text())
                observed = run(EXPORT, folder, "--candidate", folder / "peft_merged.safetensors")
                self.assertEqual(observed.returncode, 0, observed.stderr)
                other = "observed.json" if name == "half" else "case.json"
                self.assertEqual(observed.stdout, (folder / other).read_text())
                report = self.invoke(folder / "case.json")
                self.assertIs(report["ok"], True)
                record = trace["runs"][name]
                self.assertEqual(Fraction(report["scale"]), Fraction(record["scale"]))
                self.assertEqual(report["fan_in_fan_out"], name == "conv1d")
                if name == "half":
                    mismatch = self.invoke(folder / other, status=1)
                    self.assertEqual((mismatch["kind"], mismatch["expected"], mismatch["actual"]),
                                     ("weight", "2049", "2048"))
                    self.assertEqual(report["output"], ["6147"])
                    self.assertEqual(record["separate"], [6148])
                    self.assertEqual(record["merged"], [6144])
                else:
                    self.assertEqual(record["separate"], record["merged"])
                    self.assertEqual(list(map(Fraction, report["output"])),
                                     list(map(Fraction, record["separate"])))

    def test_coefficients_via_basis_vectors(self):
        rng = random.Random(0xC0FFEE)
        requests = []
        expected = []
        for idx in range(160):
            fan, rs = bool(idx & 1), bool(idx & 2)
            i, o = rng.randint(1, 5), rng.randint(1, 5)
            rank = rng.choice([1, 4, 9]) if rs else rng.randint(1, 6)
            req = oracle(rng, fan, rs, rank, i, o)
            requests.append(req)
            expected.append({"ok": True, "kind": "verified", "output": req["claimed_output"],
                             "scale": req["claimed_scale"], "fan_in_fan_out": fan})
            requests.append(req | {"claimed_scale": str(Fraction(req["claimed_scale"]) + 1)})
            expected.append({"ok": False, "kind": "scale", "expected": req["claimed_scale"]})
            p, q = rng.randrange(o), rng.randrange(i)
            wrong = deepcopy(req)
            row, col = (q, p) if fan else (p, q)
            before = wrong["claimed_merged"][row][col]
            after = str(Fraction(before) - 1)
            wrong["claimed_merged"][row][col] = after
            requests.append(wrong)
            expected.append({"ok": False, "kind": "weight", "expected": before, "actual": after,
                             "out": p, "in": q, "witness_input": [str(int(j == q)) for j in range(i)]})
            wrong = deepcopy(req)
            wrong["claimed_output"][p] = str(Fraction(wrong["claimed_output"][p]) + 1)
            requests.append(wrong)
            expected.append({"ok": False, "kind": "output", "expected": req["claimed_output"]})
        result = run([CLI], data="\n".join(map(json.dumps, requests)) + "\n")
        self.assertEqual(result.returncode, 1, result.stderr)
        actual = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual(len(actual), 640)
        for idx, (got, want) in enumerate(zip(actual, expected, strict=True)):
            self.assertEqual(got, want, f"case {idx}: {requests[idx]}")
        print("160 exact Fraction cases and 480 independently mutated claims passed.")

    def test_failures(self):
        for name, kind, status in [("scale", "scale", 1), ("layout", "input", 2),
                                   ("crossed", "input", 2), ("hidden-weight", "weight", 1)]:
            report = self.invoke(EX / "bad" / (name + ".json"), status=status)
            self.assertIs(report["ok"], False)
            self.assertEqual(report["kind"], kind)
            if name == "hidden-weight":
                self.assertEqual(report["witness_input"], ["0", "0", "1"])
        req = json.loads((EX / "linear/case.json").read_text())
        malformed = [req | patch for patch in (
            {"r": 0}, {"r": 65}, {"r": -1}, {"r": True}, {"r": 1.2},
            {"fan_in_fan_out": 1}, {"use_rslora": True}, {"in_features": "3"},
            {"schema": "other"}, {"other": 1}, {"bias": []}, {"input": [1, 2, 3]},
            {"lora_A": [["1"], ["0"]]}, {"base": None}, {"claimed_merged": []})]
        malformed.extend(req | {"lora_alpha": x} for x in
                         ("+1", "-0", "01", "2/2", "3/0", "1/1", "1/2/3", "123" * 54, "1/-3"))
        raw = json.dumps(req)
        lines = [json.dumps(obj) for obj in malformed] + [
            '{"r":2,' + raw[1:], raw.replace('"r": 2', '"r": 1e9999999999'),
            raw.replace('"r": 2', '"r": 1E+0'), raw.replace('"r"', '"\\u0072"'),
            raw + "x", "[[[[{}]]]]", "1", "{}", " " * (1 << 20) + raw]
        proc = run([CLI], data="\n".join(lines) + "\n")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        reports = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(reports), len(lines))
        for line, report in zip(lines, reports, strict=True):
            self.assertEqual(report["kind"], "input", line[:300])
        self.assertEqual(run([CLI], data="").returncode, 2)
        self.assertEqual(run([CLI], "--unknown").returncode, 2)
        self.assertEqual(run([CLI], EX / "missing").returncode, 2)

    def test_half_rounding(self):
        def half(x):
            return struct.unpack("<e", struct.pack("<e", x))[0]

        separate = half(half(2048 * 3) + half(1 * half(1 * 3)))
        merged = half(half(2048 + half(1 * 1)) * 3)
        self.assertEqual(self.invoke("--rounding"),
                         {"exact": 6147, "separate": separate, "merged": merged})
        self.assertNotEqual(separate, merged)


class Bundle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "case"
        shutil.copytree(EX / "linear", self.path)

    def rejects(self, *args):
        proc = run(EXPORT, self.path, *args)
        self.assertEqual(proc.returncode, 2, (proc.stdout, proc.stderr))
        self.assertNotIn("Traceback", proc.stderr)

    def test_config(self):
        path = self.path / "adapter_config.json"
        orig = json.loads(path.read_bytes())
        for patch in ({"peft_type": "OTHER"}, {"r": 0}, {"r": 3}, {"r": True},
                      {"use_rslora": True}, {"use_dora": True}, {"lora_bias": True},
                      {"rank_pattern": {"proj": 1}}, {"alpha_pattern": {"proj": 12}},
                      {"bias": "all"}, {"lora_dropout": 0.5}, {"fan_in_fan_out": True},
                      {"lora_alpha": "3"}, {"unknown_feature": 1}, {"use_qalora": True},
                      {"target_modules": ["a", "b"]}, {"modules_to_save": ["head"]}):
            with self.subTest(patch=patch):
                path.write_text(json.dumps(orig | patch))
                self.rejects()
        path.write_text('{"r": 2,' + json.dumps(orig)[1:])
        self.rejects()

    def test_tensors(self):
        path = self.path / "adapter_model.safetensors"
        data = path.read_bytes()
        end = 8 + int.from_bytes(data[:8], "little")
        header = json.loads(data[8:end])
        key = "base_model.model.proj.lora_A.weight"
        payload = data[end:]

        def replace(obj, body=payload):
            msg = json.dumps(obj).encode()
            path.write_bytes(len(msg).to_bytes(8, "little") + msg + body)

        for patch in ({"shape": [6]}, {"shape": [0, 3]}, {"data_offsets": [16, 40]},
                      {"data_offsets": [0, 25]}, {"dtype": "I32"}, {"shape": [True, 6]}):
            replace(header | {key: header[key] | patch})
            self.rejects()
        wrong = deepcopy(header)
        wrong[key.replace(".weight", ".default.weight")] = wrong.pop(key)
        replace(wrong)
        self.rejects()
        for body in (payload[:-1], payload + b"!", struct.pack("<f", float("nan")) + payload[4:],
                     struct.pack("<f", float("inf")) + payload[4:]):
            replace(header, body)
            self.rejects()
        path.write_bytes(data)
        self.rejects("--candidate", EX / "half/peft_merged.safetensors")
        candidate = self.path / "peft_merged.safetensors"
        merged = candidate.read_bytes()
        off = 8 + int.from_bytes(merged[:8], "little")
        start = json.loads(merged[8:off])["proj.bias"]["data_offsets"][0]
        candidate.write_bytes(merged[:off + start] + struct.pack("<f", 44) + merged[off + start + 4:])
        self.rejects("--candidate", candidate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
