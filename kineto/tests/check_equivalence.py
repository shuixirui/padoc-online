"""Check that the Kineto logger and the Chrome JSON export describe one trace.

Profiles a small training loop, exports the same profile as both stock Chrome
trace JSON and a PADOC artifact through the ``padoc://`` logger, then runs
``padoc verify`` to compare the artifact against the JSON event by event. Both
outputs come from one save because PyTorch allows a profile to be saved only
once.

    python check_equivalence.py --padoc ../../target/release/padoc [--device cuda]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import torch
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import padoc_kineto  # noqa: E402


def run_workload(device: str, steps: int, **profile_kwargs):
    model = torch.nn.Sequential(
        *[
            torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU())
            for _ in range(4)
        ]
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(32, 256, device=device)

    def step(i: int) -> None:
        with record_function(f'step "{i}"\\path'):
            optimizer.zero_grad()
            model(x).sum().backward()
            optimizer.step()

    for i in range(5):
        step(i)
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize()
    with profile(activities=activities, **profile_kwargs) as prof:
        for i in range(steps):
            step(i)
        if device == "cuda":
            torch.cuda.synchronize()
    return prof


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--padoc", required=True, help="path to the padoc CLI")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--keep", help="directory to keep the outputs in")
    args = parser.parse_args()

    cases = {
        "default": {},
        "shapes_stack_memory": {
            "record_shapes": True,
            "with_stack": True,
            "profile_memory": True,
        },
    }
    out_dir = args.keep or tempfile.mkdtemp(prefix="padoc-kineto-")
    os.makedirs(out_dir, exist_ok=True)
    failed = False
    for name, kwargs in cases.items():
        prof = run_workload(args.device, args.steps, **kwargs)
        json_path = os.path.join(out_dir, f"{name}.json")
        padoc_path = os.path.join(out_dir, f"{name}.padoc")
        for path in (json_path, padoc_path):
            if os.path.exists(path):
                os.remove(path)

        padoc_kineto.export_padoc(prof, padoc_path, chrome_trace=json_path)

        result = subprocess.run(
            [args.padoc, "verify", json_path, "--artifact", padoc_path],
            capture_output=True,
            text=True,
        )
        ok = result.returncode == 0
        failed |= not ok
        print(
            f"[{'ok' if ok else 'FAIL'}] {name} ({args.device}): "
            f"json {os.path.getsize(json_path)} B, "
            f"padoc {os.path.getsize(padoc_path)} B"
        )
        print("    " + result.stdout.strip().replace("\n", "\n    "))
        if not ok:
            print("    " + result.stderr.strip().replace("\n", "\n    "))

    # An existing artifact is never overwritten; the failure reaches Python.
    prof = run_workload(args.device, 2)
    try:
        padoc_kineto.export_padoc(prof, padoc_path)
    except RuntimeError as error:
        print(f"[ok] overwrite refused: {str(error).splitlines()[0]}")
    else:
        failed = True
        print("[FAIL] exporting over an existing artifact did not raise")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
