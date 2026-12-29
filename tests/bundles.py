"""Raw PEFT file, recorded-output and certificate binding regressions."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CHECK = (sys.executable, ROOT / "scripts/verify_peft.py")


class RawBundle(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.folder = self.tmp / "moved data"
        shutil.copytree(EXAMPLES / "conv1d", self.folder)
        self.proof = self.tmp / "A proof.lean"

    def command(self, *args, code=0, stdout_json=True):
        result = subprocess.run([*CHECK, *args], cwd=self.tmp, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, code, (result.stdout[:600], result.stderr[:600]))
        if not stdout_json:
            return result.stdout
        report = json.loads(result.stdout)
        self.assertEqual(report["valid"], code == 0, report)
        return report

    def emit(self, *args):
        proof = self.command("--emit-lean", *args, stdout_json=False)
        self.proof.write_bytes(proof)
        return proof

    def mismatch(self):
        report = self.command("--certificate", self.proof, self.folder, code=1)
        self.assertEqual(report, {"valid": False, "error": "certificate_mismatch"})

    def test_captured_coefficients_and_observations(self):
        summary = json.loads((EXAMPLES / "peft.json").read_bytes())["runs"]
        for name in ("linear", "conv1d", "rslora", "half"):
            with self.subTest(layer=name):
                src = EXAMPLES / name
                flags = ["--counterexample"] if name == "half" else []
                code = self.emit(*flags, src)
                self.assertIn(b"Lora.Peft.Payload", code)
                result = self.command(*flags, "--certificate", self.proof, src)
                self.assertTrue(result["certificate_matched"])
                if name == "half":
                    self.assertIn(b"theorem distinctOutputs", code)
                    self.assertEqual(result["theorem"], "capturedCounterexample")
                    self.assertEqual(result["detail"]["witness_input"], ["1"])
                    self.assertEqual(result["split"], ["6148"])
                    self.assertEqual(result["merged"], ["6144"])
                else:
                    self.assertEqual(result["theorem"], "capturedMerge")
                    self.assertEqual(list(map(Fraction, result["output"])), summary[name]["merged"])
                    self.assertEqual(Fraction(result["scale"]), summary[name]["scale"])
        self.assertEqual(self.command(EXAMPLES / "half", code=1)["error"], "weight_mismatch")
        self.assertEqual(self.command("--counterexample", self.folder, code=1)["error"],
                         "expected_weight_mismatch")
        self.assertEqual(self.command("--emit-lean", EXAMPLES / "half", code=1, stdout_json=False), b"")

    def test_reversible_binding_and_no_external_execution(self):
        original = self.emit(EXAMPLES / "conv1d")
        self.assertTrue(self.command("--certificate", self.proof, self.folder)["certificate_matched"])
        for name in ("input.json", "adapter_config.json", "run.json", "base.safetensors",
                     "adapter_model.safetensors", "peft_merged.safetensors"):
            with self.subTest(file=name):
                path = self.folder / name
                raw = path.read_bytes()
                if name.endswith(".json"):
                    path.write_bytes(raw + b"\n")
                else:
                    # Same tensor data and headers, different valid header padding.
                    n = int.from_bytes(raw[:8], "little")
                    path.write_bytes((n + 8).to_bytes(8, "little") + raw[8:8+n] + b" " * 8 + raw[8+n:])
                self.mismatch()
                path.write_bytes(raw)
        marker = self.tmp / "unexpected"
        self.proof.write_bytes(original + f'#eval IO.FS.writeFile "{marker}" "bad"\n'.encode())
        self.mismatch()
        self.assertFalse(marker.exists())
        # Check the kernel itself on controlled, locally generated Lean source.
        for prefix in (b"  a := [[", b"  candidate := [[", b"  split := [[", b"  merged := [["):
            start = original.index(prefix, original.index(b"def captured")) + len(prefix)
            end = original.index(b",", start)
            modified = original[:start] + str(int(original[start:end]) ^ 1).encode() + original[end:]
            altered = self.tmp / "Altered.lean"
            altered.write_bytes(modified)
            result = subprocess.run(["lake", "env", "lean", altered], cwd=ROOT,
                                    capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 1, result.stdout[:400])
            self.assertIn(b"decide", result.stdout)

    def test_actual_candidate_and_hidden_weight(self):
        candidate = self.folder / "peft_merged.safetensors"
        raw = candidate.read_bytes()
        candidate.unlink()
        self.command(self.folder, code=2)  # case.json exists but must never substitute for the file
        start = 8 + int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8:start])
        # Storage is [in,out]. Alter (in=2,out=0) where x[2] vanishes.
        off = start + header["proj.weight"]["data_offsets"][0] + 4 * (2 * 2)
        self.assertEqual(struct.unpack_from("<f", raw, off), (-2.5,))
        candidate.write_bytes(raw[:off] + struct.pack("<f", 0) + raw[off + 4:])
        report = self.command(self.folder, code=1)
        self.assertEqual(report["error"], "weight_mismatch")
        self.assertEqual(report["detail"]["witness_input"], ["0", "0", "1"])
        report = self.command("--counterexample", self.folder)
        self.assertEqual(report["split"], report["merged"])
        self.assertEqual(report["detail"]["out"], 0)
        self.assertEqual(report["detail"]["in"], 2)

    def test_observations(self):
        file = self.folder / "run.json"
        data = json.loads(file.read_bytes())
        file.unlink()
        self.command(self.folder, code=2)
        for key in data:
            file.write_text(json.dumps({k: v for k, v in data.items() if k != key}))
            self.command(self.folder, code=2)
        for update in ({"dtype": "F16"}, {"layer": "torch.nn.Linear"}, {"extra": 1},
                       {"scale_f64_le": "ff"}, {"merged_le": True}, {"input_le": "NaN"},
                       {"separate_le": struct.pack("<ff", 1.0, float("inf")).hex()}):
            file.write_text(json.dumps(data | update))
            self.command(self.folder, code=2)
        file.write_text('{"layer":"torch.nn.Linear",' + json.dumps(data)[1:])
        self.command(self.folder, code=2)
        for key, reason in (("input_le", "input_mismatch"), ("merged_le", "merged_output_mismatch"),
                            ("separate_le", "output_mismatch"), ("scale_f64_le", "scale_mismatch")):
            bad = deepcopy(data)
            raw = bytes.fromhex(data[key])
            bad[key] = (bytes([raw[0] ^ 1]) + raw[1:]).hex()
            file.write_text(json.dumps(bad))
            self.assertEqual(self.command(self.folder, code=1)["error"], reason)
        # Equal lies on both branches do not prove the actual candidate computation.
        same = struct.pack("<ff", 0.0, 0.0).hex()
        file.write_text(json.dumps(data | {"separate_le": same, "merged_le": same}))
        self.assertEqual(self.command(self.folder, code=1)["error"], "output_mismatch")

    def test_config_underflow_and_explicit_negative_pair(self):
        cfg = self.folder / "adapter_config.json"
        raw = cfg.read_bytes()
        cfg.write_bytes(raw.replace(b'"lora_dropout": 0.0', b'"lora_dropout": 1e-900'))
        self.command(self.folder, code=2)
        self.emit("--counterexample", EXAMPLES / "half")
        self.folder = self.tmp / "counterexample"
        shutil.copytree(EXAMPLES / "half", self.folder)
        path = self.folder / "input.json"
        path.write_bytes(path.read_bytes() + b"\n")
        report = self.command("--counterexample", "--certificate", self.proof, self.folder, code=1)
        self.assertEqual(report["error"], "certificate_mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
