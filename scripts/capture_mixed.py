#!/usr/bin/env python3
"""Capture real PEFT mixed batches, disabled inference and a simultaneous merge on CPU."""

import argparse
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["HF_HUB_OFFLINE"] = "1"

import peft
import torch
import transformers

from export import require

ROOT = Path(__file__).resolve().parents[1]
UNITS = 2
BASE = "__base__"
PROBES = [[7, 4, 0], [7, 4, 0], [2, -1, 0], [2, -1, 1], [-1, 0, 2], [0, 1, 1]]
# rank 1, scale 2 and rank 2, scale 3/2. Their actions agree at (7,4,0)
# but differ on (1,0,0), so a wrong dispatch can escape a sample-output check.
FACTORS = {
    "amber": (2, [[1, -1, 0]], [[1], [2]]),
    "blue": (3, [[0, 1, 0], [0, 0, 1]], [[1, -1], [2, 1]]),
}


def fixed(x):
    """No rounding. Reject a capture even slightly outside the exact grid."""
    if isinstance(x, torch.Tensor):
        require(x.device.type == "cpu" and x.dtype == torch.float32, "expected CPU F32")
        return fixed(x.tolist())
    if isinstance(x, list):
        return [fixed(v) for v in x]
    ticks = x * UNITS
    require(ticks == int(ticks), "off-grid value")
    return int(ticks)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 2)
        self.proj.weight.copy_(torch.tensor([[1, 2, -1], [0, -2, 4]]))
        self.proj.bias.copy_(torch.tensor([0.5, -1]))

    def forward(self, x):
        return self.proj(x)


def make_model():
    model = None
    for name, (alpha, a, b) in FACTORS.items():
        config = peft.LoraConfig(target_modules=["proj"], r=len(a), lora_alpha=alpha, lora_dropout=0.0)
        if model is None:
            model = peft.get_peft_model(Toy(), config, adapter_name=name, autocast_adapter_dtype=False)
        else:
            model.add_adapter(name, config)
        layer = model.base_model.model.proj
        layer.lora_A[name].weight.copy_(torch.tensor(a))
        layer.lora_B[name].weight.copy_(torch.tensor(b))
    return model.eval(), layer


def observe(model, layer, x, names):
    """Log the names arriving at the PEFT layer and the actual per-adapter rows."""
    dispatch = []
    groups = {name: {} for name in FACTORS}

    def read_names(module, args, kwargs, out):
        require(torch.equal(args[0], x), "layer input changed")
        dispatch.append(list(kwargs["adapter_names"]))

    def monitor(name, is_a):
        def observe_branch(module, args, out):
            group = groups[name]
            if is_a:
                require(not group, "adapter called twice")
                group.update(gather=fixed(args[0]), hidden=fixed(out))
            else:
                require(group["hidden"] == fixed(args[0]) and "response" not in group,
                        "unexpected A to B connection")
                group.update(response=fixed(out))
        return observe_branch

    hooks = [layer.register_forward_hook(read_names, with_kwargs=True)]
    for name in FACTORS:
        hooks.append(layer.lora_A[name].register_forward_hook(monitor(name, True)))
        hooks.append(layer.lora_B[name].register_forward_hook(monitor(name, False)))
    try:
        mixed = model(x, adapter_names=list(names))
    finally:
        for hook in hooks:
            hook.remove()
    require(len(dispatch) == 1, "expected one call to proj")
    return dispatch[0], groups, mixed


@torch.no_grad()
def record(case):
    model, layer = make_model()
    x = torch.tensor(PROBES, dtype=torch.float32)
    active = list(FACTORS)
    requests = ["amber", "blue", BASE, "blue", "amber", BASE]
    if case == "reversed":
        active.reverse()
        requests[3], requests[4] = requests[4], requests[3]
    # The single-row reference always uses the caller's original request.
    reference = []
    for row, name in zip(x.split(1), requests, strict=True):
        if name == BASE:
            with model.disable_adapter():
                reference.append(model(row))
        else:
            model.set_adapter(name, inference_mode=True)
            reference.append(model(row))
    sent = requests.copy()
    if case == "bad":
        sent[0], sent[1] = sent[1], sent[0]
    dispatch, groups, mixed = observe(model, layer, x, sent)
    require(dispatch == sent, "injection did not reach the PEFT layer")
    require(torch.equal(mixed, torch.cat(reference)), "expected a sample-invisible route change")

    entries = []
    for name in FACTORS:
        entries.append(dict(name=name, alpha=layer.lora_alpha[name], rank=layer.r[name],
                            scale=fixed(layer.scaling[name]), a=fixed(layer.lora_A[name].weight),
                            b=fixed(layer.lora_B[name].weight), delta=fixed(layer.get_delta_weight(name)),
                            **groups[name]))
    base = layer.get_base_layer()
    capture = dict(schema="lean-lora/mixed-cpu-v1", device="cpu", dtype="F32", layer="torch.nn.Linear",
                   torch=str(torch.__version__), peft=peft.__version__, transformers=transformers.__version__,
                   units=UNITS, base=fixed(base.weight), bias=fixed(base.bias), adapters=entries,
                   inputs=fixed(x), requested=requests, dispatched=dispatch, mixed=fixed(mixed),
                   isolated=fixed(torch.cat(reference)))
    # PEFT's tuner accepts multiple active adapters. This is a separate
    # forward pass on the same layer, without the adapter_names override.
    model.base_model.set_adapter(active, inference_mode=True)
    require(layer.active_adapters == active, "wrong active list")
    stacked = model(x)
    with model.disable_adapter():
        require(layer.disable_adapters, "disable_adapter was ineffective")
        disabled = model(x)
    require(not layer.disable_adapters and layer.active_adapters == active, "did not restore active list")
    capture.update(active=list(layer.active_adapters), stacked=fixed(stacked), disabled=fixed(disabled))
    # A partial merge is legal in PEFT 0.22.0. The merged layer now runs
    # only the merged weights, even though the active list still has two names.
    order = active[::-1]
    if case == "partial":
        order = order[:1]
    model.base_model.merge_adapter(adapter_names=order, safe_merge=True)
    merged = model(x)
    require(layer.merged_adapters == order and layer.active_adapters == active, "merge order changed")
    require(torch.equal(stacked, merged) == (case != "partial"), "unexpected merge result")
    capture.update(merge_order=list(layer.merged_adapters), merged_weight=fixed(base.weight),
                   merged_bias=fixed(base.bias), merged=fixed(merged))
    return capture


@torch.no_grad()
def sweep():
    """Compare every assignment for the six probes to individual PEFT calls."""
    model, _ = make_model()
    x = torch.tensor(PROBES, dtype=torch.float32)
    with model.disable_adapter():
        single = {BASE: [model(row) for row in x.split(1)]}
    for name in FACTORS:
        model.set_adapter(name, inference_mode=True)
        single[name] = [model(row) for row in x.split(1)]
    distinct = set()
    checked = 0
    for choices in product(single, repeat=len(x)):
        y = model(x, adapter_names=list(choices))
        expected = torch.cat([single[name][j] for j, name in enumerate(choices)])
        require(torch.equal(y, expected), f"mixed vs isolated mismatch at {choices}")
        distinct.add(tuple(y.flatten().tolist()))
        checked += 1
    require((checked, len(distinct)) == (729, 324), "changed probe collisions")
    e0 = torch.tensor([[1, 0, 0], [1, 0, 0]], dtype=torch.float32)
    basis = model(e0, adapter_names=["amber", "blue"])
    require(fixed(basis[:, 0]) == [7, 3], "unexpected basis result")
    return checked, len(distinct)


def capture(folder):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    counts = sweep()
    good = record("good")
    bad = record("bad")
    require(dict(bad, dispatched=good["dispatched"]) == good, "another observation changed")
    records = {"mixed": good, "mixed-bad": bad, "mixed-reversed": record("reversed"),
               "mixed-partial": record("partial")}
    for name, row in records.items():
        # One field per line, with dense matrices for comparing all four files.
        lines = [f"  {json.dumps(key)}: {json.dumps(value, sort_keys=True)}" for key, value in row.items()]
        (folder / (name + ".json")).write_bytes(("{\n" + ",\n".join(lines) + "\n}\n").encode())

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write four observations to a fresh directory")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir()
        capture(args.out)
        return
    with TemporaryDirectory() as scratch:
        checked, distinct = capture(Path(scratch))
        for file in sorted(Path(scratch).iterdir()):
            require(file.read_bytes() == (ROOT / "examples" / file.name).read_bytes(), f"drift in {file.name}")
    print(f"{checked} PEFT dispatches matched isolated calls, with {distinct} distinct output matrices.")
    print("PEFT CPU mixed replay matched 4 captures, including the invisible swap and partial merge.")


if __name__ == "__main__":
    main()
