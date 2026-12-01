# PADOC Kineto logger

Writes a PADOC artifact directly from `torch.profiler`, without exporting and
re-parsing a Chrome trace JSON file.

The plugin registers a `padoc://` output protocol with the Kineto instance
inside PyTorch. When a finished profile is saved to such a URL, Kineto replays
its in-memory activities into the plugin, which compresses them as they
arrive.

```python
import torch
import padoc_kineto

with torch.profiler.profile() as prof:
    train()
padoc_kineto.export_padoc(prof, "run.padoc")
```

With a profiler schedule, write one artifact per cycle:

```python
torch.profiler.profile(
    schedule=torch.profiler.schedule(wait=0, warmup=1, active=100),
    on_trace_ready=padoc_kineto.trace_handler("./artifacts"),
)
```

The artifacts are ordinary `.padoc` files for `padoc inspect`, `analyze`, and
`decompress`.

## Bounded windows for long runs

A profiler window keeps all of its events in memory until it stops, so a
window sized in steps can exhaust memory when the steps turn out to be large.
`WindowedProfiler` sizes windows by event count instead: when the current
window holds about `max_events` events it is stopped, written as an artifact,
and replaced by a new one.

```python
with padoc_kineto.WindowedProfiler("./artifacts", max_events=2_000_000) as prof:
    for batch in loader:
        train(batch)
        prof.step()
```

`./artifacts` then holds `window.00000.padoc`, `window.00001.padoc`, … and a
`manifest.json` with each window's event count and step range.

- The limit is checked in `step()`. A window can exceed it by the events of
  one step, and a single step cannot be split.
- Kineto does not report how many events it holds while recording. The size
  is estimated from a live count of framework operations and the
  events-per-operation ratio measured on earlier windows; the first window is
  one step long to measure that ratio.
- The switch runs inside `step()` and blocks the calling thread, so that
  thread loses no events. Work on other threads during the switch is not
  recorded.
- Every switch writes a file. On a slow or networked filesystem that write
  dominates the cost of small windows; use node-local storage.

`tests/check_windowed.py` checks the limit, the step ranges, and the artifacts
on a live run.

## Build

The plugin is compiled against the Kineto headers shipped in the PyTorch wheel
and must be rebuilt for each PyTorch version. It needs Linux, a C++20
compiler, and a PyTorch build with Kineto.

```bash
cd kineto
PADOC_PYTHON=/path/to/python cargo build --release   # the python that has torch
export PYTHONPATH=$PWD/python
```

`padoc_kineto` looks for `target/release/libpadoc_kineto.so` next to the
`python` directory; set `PADOC_KINETO_LIB` to use another location.

Developed and tested against PyTorch 2.15.0.

## What the artifact contains

The logger describes each record the way Kineto's Chrome trace writer would,
so the artifact holds the same events PADOC stores when it compresses the file
from `prof.export_chrome_trace`. `tests/check_equivalence.py` checks this on a
live profile with `padoc verify`:

```bash
python tests/check_equivalence.py --padoc ../target/release/padoc [--device cuda]
```

As with file input, timestamps and durations are stored as whole microseconds
and only the `traceEvents` content is kept.

## Limitations

- Compression runs when a window is saved. Within a window Kineto still
  buffers every event in memory; `WindowedProfiler` bounds that by bounding
  the window.
- PyTorch allows a profile to be saved once. `export_padoc` therefore cannot
  be combined with `prof.export_chrome_trace` on the same profile. Pass
  `chrome_trace="run.json"` to `export_padoc` to also get Kineto's JSON from
  the same save.
- Only the default Kineto backend is supported, not the `cuspy` backend.
- An existing artifact is never overwritten; the export raises instead.
