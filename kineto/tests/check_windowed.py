"""Check that WindowedProfiler bounds each window and loses no steps.

Runs a training loop under ``WindowedProfiler`` with a small event limit, then
checks the windows it wrote: the limit is respected, the step ranges are
contiguous, and every artifact is readable and holds the reported events.

    python check_windowed.py --padoc ../../target/release/padoc [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import torch
from torch.profiler import ProfilerActivity

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import padoc_kineto  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--padoc", required=True, help="path to the padoc CLI")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--max-events", type=int, default=20_000)
    parser.add_argument("--keep", help="empty directory to keep the outputs in")
    args = parser.parse_args()

    model = torch.nn.Sequential(
        *[
            torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU())
            for _ in range(4)
        ]
    ).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(32, 256, device=args.device)

    def step() -> None:
        optimizer.zero_grad()
        model(x).sum().backward()
        optimizer.step()

    for _ in range(5):
        step()
    activities = [ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(ProfilerActivity.CUDA)

    out_dir = args.keep or tempfile.mkdtemp(prefix="padoc-windowed-")
    started = time.perf_counter()
    with padoc_kineto.WindowedProfiler(
        out_dir, max_events=args.max_events, activities=activities
    ) as prof:
        for _ in range(args.steps):
            step()
            prof.step()
    elapsed = time.perf_counter() - started

    windows = prof.windows
    problems: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    with open(prof.manifest_path) as f:
        manifest = json.load(f)
    check(manifest["windows"] == windows, "manifest does not match the windows written")
    check(len(windows) >= 4, f"expected several windows, got {len(windows)}")
    check(windows[0]["end_step"] == 1, "the first window should be one calibration step")

    expected_first = 0
    for index, window in enumerate(windows):
        check(
            window["first_step"] == expected_first,
            f"window {index} starts at step {window['first_step']}, expected {expected_first}",
        )
        expected_first = window["end_step"]
        full = 0 < index < len(windows) - 1
        if full:
            # One step of overshoot plus drift in the events-per-operation ratio.
            check(
                0.5 * args.max_events <= window["events"] <= 1.25 * args.max_events,
                f"window {index} holds {window['events']} events for a limit of {args.max_events}",
            )
        else:
            check(
                window["events"] <= 1.25 * args.max_events,
                f"window {index} holds {window['events']} events for a limit of {args.max_events}",
            )
        result = subprocess.run(
            [args.padoc, "inspect", os.path.join(out_dir, window["artifact"])],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            problems.append(f"window {index} is unreadable: {result.stderr.strip()}")
        else:
            instances = json.loads(result.stdout)["event_instances"]
            check(
                instances == window["events"],
                f"window {index} reports {window['events']} events but holds {instances}",
            )
    check(expected_first == args.steps, f"windows end at step {expected_first}, not {args.steps}")

    sizes = [w["events"] for w in windows]
    print(
        f"{args.device}: {args.steps} steps in {elapsed:.2f}s, {len(windows)} windows, "
        f"limit {args.max_events}, largest {max(sizes)}, total {sum(sizes)} events"
    )
    print("    events per window: " + " ".join(str(size) for size in sizes))
    for problem in problems:
        print(f"[FAIL] {problem}")
    if not problems:
        print("[ok] every window is within the limit, contiguous, and readable")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
