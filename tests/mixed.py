"""Offline checks of the mixed PEFT profile, controls and certificate protocol."""

from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_mixed.py"
sys.path.insert(0, str(SCRIPT.parent))
from verify_mixed import certificate

GOOD = ROOT / "examples" / "mixed.json"
BASE = "__base__"


def oracle(seed, n, m, o, i):
    """Small integer cases. Build the effective weight columns with basis probes."""
    rng = random.Random(seed)

    def vec(k):
        return [rng.randrange(-2, 3) for _ in range(k)]

    def apply(w, x):
        return [sum(a * b for a, b in zip(row, x, strict=True)) for row in w]

    def update(e, x):
        return [e["scale"] * y for y in apply(e["b"], apply(e["a"], x))]

    def columns(f):
        probes = [f([int(k == j) for k in range(i)]) for j in range(i)]
        return [list(col) for col in zip(*probes, strict=True)]

    def project(x, names):
        ys = [update(bank[a], x) for a in names if a != BASE]
        return [sum(parts) for parts in zip(apply(base, x), bias, *ys, strict=True)]

    names = [f"model-{k}" for k in range(n)]
    requests = [rng.choice([BASE, *names]) if seed else BASE for _ in range(m)]
    active = rng.sample(names, n if seed <= 1 else rng.randint(1, n))
    base, bias, xs = [vec(i) for _ in range(o)], vec(o), [vec(i) for _ in range(m)]
    bank = {}
    for j, name in enumerate(names):
        r, s = 1 + (seed + j) % 4, rng.choice([-2, -1, 1, 2])
        a, b = [vec(i) for _ in range(r)], [vec(r) for _ in range(o)]
        gather = [x for x, key in zip(xs, requests, strict=True) if key == name]
        hidden = [apply(a, x) for x in gather]
        e = dict(name=name, rank=r, alpha=r * s, a=a, b=b, scale=s, gather=gather, hidden=hidden,
                 response=[apply(b, h) for h in hidden])
        e["delta"] = columns(lambda x: update(e, x))
        bank[name] = e
    mixed = [project(x, [name]) for x, name in zip(xs, requests, strict=True)]
    stacked = [project(x, active) for x in xs]
    merged = columns(lambda x: [a - b for a, b in zip(project(x, active), bias, strict=True)])
    return dict(schema="lean-lora/mixed-cpu-v1", torch="2.16.0+cpu", peft="0.22.0", transformers="5.27.1",
                layer="torch.nn.Linear", dtype="F32", device="cpu", units=1, inputs=xs, base=base, bias=bias,
                adapters=list(bank.values()), requested=requests, dispatched=requests, mixed=mixed,
                isolated=mixed, disabled=[project(x, []) for x in xs], stacked=stacked, active=active,
                merge_order=active[::-1], merged=stacked, merged_weight=merged, merged_bias=bias)


def edits(value):
    """Perturb every individual tensor coordinate and declared scale or alpha."""
    for k in (range(len(value)) if isinstance(value, list) else value):
        if isinstance(value[k], (list, dict)):
            yield from edits(value[k])
        elif type(value[k]) is int and k not in ("units", "rank"):
            value[k] += 1
            yield k
            value[k] -= 1


class Mixed(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.case = self.tmp / "input data.json"
        self.proof = self.tmp / "A proof.lean"
        self.good = json.loads(GOOD.read_bytes())

    def call(self, *args, code=0):
        proc = subprocess.run([sys.executable, "-S", SCRIPT, *args], cwd=self.tmp,
                              capture_output=True, timeout=150)
        self.assertEqual(proc.returncode, code, (proc.stdout[:500], proc.stderr[:1500]))
        result = json.loads(proc.stdout)
        self.assertIs(result["accepted"], code == 0)
        return result

    def test_real_captures(self):
        for suffix, code, failures, routes, outputs in [
            ("", 0, 0, 0, 0), ("-reversed", 0, 0, 0, 0),
            ("-bad", 1, 2, 2, 0), ("-partial", 1, 13, 0, 12),
        ]:
            path = GOOD.with_name("mixed" + suffix + ".json")
            proof = self.tmp / (path.stem + ".lean")
            report = self.call(path, "--write", proof, code=code)
            self.assertEqual(report, self.call(path, "--verify", proof, code=code))
            self.assertEqual((report["checks"], report["outputs"], report["rows"]), (118, 60, 6))
            self.assertEqual((report["differences"], report["route_mismatches"],
                              report["output_mismatches"]), (failures, routes, outputs))
            source = proof.read_text()
            if code:
                self.assertIn("theorem rejected : ¬ Matches sample", source)
                self.assertIn("theorem counterexample : ¬ Spec sample", source)
                probe = report["probe"]
                self.assertEqual((probe["basis"], probe["output"], probe["expected"], probe["actual"]),
                                 (0, 0, "7/2", "3/2"))
            else:
                self.assertIn("theorem conclusion : Spec sample := Lora.Mixed.sound checked", source)
            obs = json.loads(path.read_bytes())
            if suffix == "-bad":
                self.assertEqual(dict(obs, dispatched=self.good["dispatched"]), self.good)
                self.assertIn("theorem matchesIsolated", source)
            if suffix == "-partial":
                self.assertEqual(obs["active"], self.good["active"])
                self.assertIn("theorem allMergedDiffer", source)
            if suffix == "-reversed":
                self.assertNotEqual(obs["mixed"], self.good["mixed"])
                self.assertEqual(obs["merged_weight"], self.good["merged_weight"])
                self.assertEqual(obs["stacked"], self.good["stacked"])
            if suffix:
                self.mismatch(GOOD, proof)
                self.mismatch(path, self.tmp / "mixed.lean")

    def mismatch(self, path, proof):
        raw = proof.read_bytes()
        self.assertEqual(self.call(path, "--verify", proof, code=2)["error"], "certificate mismatch")
        self.assertEqual(raw, proof.read_bytes())

    def test_binding_and_inert_proofs(self):
        self.call(GOOD, "--write", self.proof)
        data = self.proof.read_bytes()
        self.case.write_bytes(GOOD.read_bytes())
        self.call(self.case, "--verify", self.proof)
        self.case.write_bytes(GOOD.read_bytes() + b"\n")
        alt = self.tmp / "Fresh.lean"
        self.call(self.case, "--write", alt)
        self.mismatch(self.case, self.proof)
        self.mismatch(GOOD, alt)
        self.call(GOOD, "--write", alt, code=2)
        marker = self.tmp / "unexpected"
        for tampered in (data[:-1], data + f'#eval IO.FS.writeFile "{marker}" "bad"\n'.encode()):
            self.proof.write_bytes(tampered)
            self.mismatch(GOOD, self.proof)
            self.assertFalse(marker.exists())

    def test_arbitrary_inputs_and_mutations(self):
        proofs = []

        def check(raw, expected):
            source, report = certificate(raw)
            self.assertIs(report["accepted"], expected, (len(proofs), report))
            proofs.append(source.decode())

        for seed in range(64):
            rng = random.Random(seed)
            dims = [rng.randint(1, limit) for limit in [4, 8, 4, 4]]
            if seed <= 1:
                dims = [1, 1, 1, 1] if not seed else [4, 8, 4, 4]
            raw = json.dumps(oracle(seed, *dims)).encode()
            check(raw, True)
            if seed < 4:
                self.case.write_bytes(raw)
                self.call(self.case)
        t = deepcopy(self.good)
        count = 0
        for _ in edits(t):
            count += 1
            check(json.dumps(t).encode(), False)
        self.assertEqual(t, self.good)
        self.assertEqual(count, 151)
        print(f"64 independent mixed projections and {count} scalar edits checked on the host.")
        if os.environ.get("LORA_FULL_KERNEL") == "1":
            # Only collect freshly generated trusted proofs. Batch their
            # imports and isolate the declarations to keep replay affordable.
            for start in range(0, len(proofs), 12):
                lines = ["import Lora.Mixed"]
                for j, source in enumerate(proofs[start:start + 12], start):
                    text = source.removeprefix("import Lora.Mixed\n")
                    lines.append(text.replace("namespace Observed\n", f"namespace Check{j}\n")
                                 .replace("end Observed\n", f"end Check{j}\n"))
                path = self.tmp / f"Batch{start}.lean"
                path.write_text("\n".join(lines))
                subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000",
                                "-DwarningAsError=true", path], cwd=ROOT, check=True, timeout=180)
            print(f"Kernel replay passed for all {len(proofs)} generated claims.")

    def test_shape_preserving_faults(self):
        for field in ("gather", "hidden", "response"):
            t = deepcopy(self.good)
            t["adapters"][0][field].reverse()
            self.case.write_text(json.dumps(t))
            r = self.call(self.case, code=1)
            self.assertEqual(r["first"]["error"], field + " mismatch")
            self.assertEqual(r["output_mismatches"], 0)
        for field in ("mixed", "disabled", "stacked", "merged_weight", "merged_bias"):
            t = deepcopy(self.good)
            if field == "merged_bias":
                t[field][0] += 1
            else:
                t[field][0][0] += 1
            if field in ("mixed", "stacked"):
                t["isolated" if field == "mixed" else "merged"] = t[field]
            self.case.write_text(json.dumps(t))
            self.call(self.case, code=1)
        for field in ("active", "merge_order"):
            t = self.good | {field: ["amber", "amber"]}
            self.case.write_text(json.dumps(t))
            self.call(self.case, code=1)

    def test_cross_terms_and_bias(self):
        # Pad the first adapter to rank 2 and form (2B1 + 1.5B2)(A1 + A2).
        # This introduces cross terms. Even two agreeing outputs miss the error.
        t = deepcopy(self.good)
        t["merged_weight"] = [[9, 4, -5], [14, -4, 11]]
        t["merged"] = t["stacked"] = [
            [sum(a * b // 2 for a, b in zip(w, x, strict=True)) + bias
             for w, bias in zip(t["merged_weight"], t["bias"], strict=True)]
            for x in t["inputs"]]
        self.case.write_text(json.dumps(t))
        r = self.call(self.case, code=1)
        self.assertEqual(r["first"]["error"], "merged coefficient mismatch")
        self.assertEqual(r["probe"]["path"], "merge")
        # A matching basis set can hide compensating edits in an affine map.
        t = deepcopy(self.good)
        t["merged_bias"][0] += 1
        t["merged_weight"][0] = [v - 1 for v in t["merged_weight"][0]]
        self.case.write_text(json.dumps(t))
        r = self.call(self.case, "--write", self.proof, code=1)
        self.assertIsNone(r["probe"]["basis"])
        self.assertIn("theorem changedBias", self.proof.read_text())

    def test_invalid_profiles(self):
        for patch in ({"extra": 1}, {"dtype": "F16"}, {"peft": 22}, {"units": 0}, {"units": 3},
                      {"units": 1.0}, {"units": True}, {"base": []}, {"bias": [0, False]},
                      {"inputs": [None]}, {"active": ["absent"]}, {"active": [BASE]}, {"merge_order": []},
                      {"adapters": []}, {"requested": [BASE]}, {"merged_bias": [1, 2**21]}):
            self.case.write_text(json.dumps(self.good | patch))
            self.call(self.case, "--write", self.proof, code=2)
        for patch in ({"name": BASE}, {"name": "blue"}, {"name": 'a"\n#eval 1'},
                      {"rank": 4}, {"hidden": []}, {"a": [[1, 2]]}, {"scale": 1.0}, {"unexpected": 1}):
            t = deepcopy(self.good)
            t["adapters"][0].update(patch)
            self.case.write_text(json.dumps(t))
            self.call(self.case, "--write", self.proof, code=2)
        raw = GOOD.read_bytes()
        for data in [raw[:-3], b'{"units":2,' + raw[1:], raw + b" " * 65536, raw + b"\xff",
                     raw.replace(b'"units": 2', b'"units": 1e-900'), b'{"units":NaN}']:
            self.case.write_bytes(data)
            self.call(self.case, "--write", self.proof, code=2)
        self.assertFalse(self.proof.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
