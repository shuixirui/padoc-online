"""Write PADOC artifacts straight from ``torch.profiler``.

The plugin registers a ``padoc://`` output protocol with the Kineto instance
inside PyTorch. Saving a finished profile to such a URL compresses Kineto's
in-memory events directly, without writing or re-parsing a Chrome trace JSON
file::

    import torch
    import padoc_kineto

    with torch.profiler.profile() as prof:
        run()
    padoc_kineto.export_padoc(prof, "run.padoc")

The artifact holds the same events PADOC would store when compressing the
file from ``prof.export_chrome_trace``.
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import time
from pathlib import Path

__all__ = ["load", "export_padoc", "trace_handler", "WindowedProfiler"]

_LIBRARY_NAME = "libpadoc_kineto.so"
_CHROME_TRACE_ENV = "PADOC_KINETO_CHROME_TRACE"
_library: ctypes.CDLL | None = None


def _find_library() -> Path:
    override = os.environ.get("PADOC_KINETO_LIB")
    if override:
        return Path(override)
    here = Path(__file__).resolve().parent
    candidates = [
        here / _LIBRARY_NAME,
        here.parent / "target" / "release" / _LIBRARY_NAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"{_LIBRARY_NAME} not found (looked in {searched}); build it with "
        "`cargo build --release` in the kineto directory or set PADOC_KINETO_LIB"
    )


def load(library: str | os.PathLike[str] | None = None) -> None:
    """Load the plugin and register ``padoc://`` with Kineto. Idempotent."""
    global _library
    if _library is not None:
        return
    # The plugin resolves Kineto symbols from the libtorch already in the process.
    import torch  # noqa: F401

    lib = ctypes.CDLL(str(library) if library is not None else str(_find_library()))
    lib.padoc_kineto_register.restype = None
    lib.padoc_kineto_set_zstd_level.argtypes = [ctypes.c_int32]
    lib.padoc_kineto_set_zstd_level.restype = None
    lib.padoc_kineto_last_event_count.restype = ctypes.c_uint64
    lib.padoc_kineto_ops_start.restype = None
    lib.padoc_kineto_ops_stop.restype = None
    lib.padoc_kineto_ops_read.restype = ctypes.c_uint64
    lib.padoc_kineto_register()
    _library = lib


def export_padoc(
    prof,
    path: str | os.PathLike[str],
    zstd_level: int = 3,
    chrome_trace: str | os.PathLike[str] | None = None,
) -> int:
    """Compress the profile collected by ``prof`` into a PADOC artifact.

    ``prof`` is a stopped ``torch.profiler.profile``; with a schedule, the most
    recent cycle is exported. ``path`` must not exist yet.

    PyTorch allows a profile to be saved only once, so this cannot be combined
    with ``prof.export_chrome_trace``. To get both outputs from one profile,
    pass ``chrome_trace``: Kineto's own Chrome trace JSON is then written to
    that path during the same save.

    Returns the number of events written to the artifact.
    """
    load()
    inner = getattr(prof, "profiler", prof)
    results = getattr(inner, "kineto_results", None)
    if results is None:
        raise RuntimeError("the profiler has no finished Kineto trace to export")
    assert _library is not None
    _library.padoc_kineto_set_zstd_level(zstd_level)
    previous = os.environ.get(_CHROME_TRACE_ENV)
    if chrome_trace is not None:
        os.environ[_CHROME_TRACE_ENV] = os.path.abspath(os.fspath(chrome_trace))
    else:
        os.environ.pop(_CHROME_TRACE_ENV, None)
    try:
        results.save("padoc://" + os.path.abspath(os.fspath(path)))
    finally:
        if previous is None:
            os.environ.pop(_CHROME_TRACE_ENV, None)
        else:
            os.environ[_CHROME_TRACE_ENV] = previous
    return int(_library.padoc_kineto_last_event_count())


def trace_handler(
    dir_name: str | os.PathLike[str],
    worker_name: str | None = None,
    zstd_level: int = 3,
):
    """Return an ``on_trace_ready`` callback that writes one artifact per cycle."""

    def handler(prof) -> None:
        os.makedirs(dir_name, exist_ok=True)
        worker = worker_name or f"{socket.gethostname()}_{os.getpid()}"
        name = f"{worker}.{time.time_ns()}.padoc"
        export_padoc(prof, os.path.join(dir_name, name), zstd_level)

    return handler


class WindowedProfiler:
    """Profile a long run as a series of bounded windows, one artifact each.

    A single ``torch.profiler`` window keeps every event in memory until it is
    stopped. This wrapper stops the window once it holds about ``max_events``
    events, writes it to ``dir_name`` as a PADOC artifact, and starts the next
    one, so memory use is bounded by the window size instead of the run
    length::

        with padoc_kineto.WindowedProfiler("./artifacts", max_events=2_000_000) as prof:
            for batch in loader:
                train(batch)
                prof.step()

    The limit is checked in :meth:`step`, so call it regularly; a window can
    exceed the limit by the events of one step. Kineto does not report how
    many events it holds while recording, so the current size is estimated
    from a live count of framework operations and the events-per-operation
    ratio measured on the windows written so far. The first window is closed
    after ``calibration_steps`` steps to measure that ratio.

    Switching windows happens inside :meth:`step` and blocks the calling
    thread, so that thread loses no events; work done by other threads during
    the switch is not recorded. Each switch writes an artifact, so point
    ``dir_name`` at fast local storage. Extra keyword arguments go to
    ``torch.profiler.profile``; unless ``experimental_config`` is given, the
    windows run in ``trace_only`` mode, which makes stopping one much cheaper. ``dir_name/manifest.json`` lists the windows
    and is rewritten after each one.
    """

    def __init__(
        self,
        dir_name: str | os.PathLike[str],
        max_events: int,
        *,
        calibration_steps: int = 1,
        initial_events_per_op: float = 4.0,
        zstd_level: int = 3,
        prefix: str = "window",
        **profile_kwargs,
    ) -> None:
        if max_events <= 0:
            raise ValueError("max_events must be positive")
        if calibration_steps < 0:
            raise ValueError("calibration_steps must not be negative")
        if initial_events_per_op <= 0:
            raise ValueError("initial_events_per_op must be positive")
        for name in ("schedule", "on_trace_ready"):
            if name in profile_kwargs:
                raise ValueError(f"WindowedProfiler manages windows itself; do not pass {name}")
        self.dir_name = Path(dir_name)
        self.max_events = max_events
        self.zstd_level = zstd_level
        self.prefix = prefix
        self.windows: list[dict] = []
        self._profile_kwargs = profile_kwargs
        self._calibration_steps = calibration_steps
        self._events_per_op = float(initial_events_per_op)
        self._calibrated = False
        self._prof = None
        self._step = 0
        self._window_first_step = 0
        self._window_start_ops = 0

    def __enter__(self) -> "WindowedProfiler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    @property
    def manifest_path(self) -> Path:
        return self.dir_name / "manifest.json"

    def start(self) -> None:
        """Start the first window."""
        if self._prof is not None:
            raise RuntimeError("WindowedProfiler is already running")
        load()
        self.dir_name.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            raise FileExistsError(f"refusing to reuse output directory with {self.manifest_path}")
        assert _library is not None
        _library.padoc_kineto_ops_start()
        self._open_window()

    def stop(self) -> None:
        """Write the current window and stop profiling."""
        if self._prof is None:
            return
        try:
            self._close_window()
        finally:
            assert _library is not None
            _library.padoc_kineto_ops_stop()

    def estimated_events(self) -> int:
        """Estimated number of events held by the current window."""
        return int(self._window_ops() * self._events_per_op)

    def step(self) -> None:
        """Mark the end of a step; rotates the window when it is full."""
        if self._prof is None:
            raise RuntimeError("WindowedProfiler is not running")
        self._step += 1
        steps_in_window = self._step - self._window_first_step
        calibrating = not self._calibrated and self._calibration_steps > 0
        if self.estimated_events() >= self.max_events or (
            calibrating and steps_in_window >= self._calibration_steps
        ):
            self._close_window()
            self._open_window()

    def _window_ops(self) -> int:
        assert _library is not None
        return int(_library.padoc_kineto_ops_read()) - self._window_start_ops

    def _open_window(self) -> None:
        import torch

        assert _library is not None
        self._window_first_step = self._step
        self._window_start_ops = int(_library.padoc_kineto_ops_read())
        kwargs = dict(self._profile_kwargs)
        if kwargs.get("experimental_config") is None:
            # The windows are only ever exported, so skip building a Python
            # object per event when each one stops.
            kwargs["experimental_config"] = torch._C._profiler._ExperimentalConfig(
                trace_only=True
            )
        prof = torch.profiler.profile(**kwargs)
        prof.start()
        self._prof = prof

    def _close_window(self) -> None:
        prof, self._prof = self._prof, None
        assert prof is not None
        estimated = self.estimated_events()
        ops = self._window_ops()
        prof.stop()
        name = f"{self.prefix}.{len(self.windows):05d}.padoc"
        path = self.dir_name / name
        events = export_padoc(prof, path, self.zstd_level)
        if ops > 0 and events > 0:
            self._events_per_op = events / ops
            self._calibrated = True
        self.windows.append(
            {
                "artifact": name,
                "events": events,
                "estimated_events": estimated,
                "operations": ops,
                "first_step": self._window_first_step,
                "end_step": self._step,
                "artifact_bytes": path.stat().st_size,
            }
        )
        self._write_manifest()

    def _write_manifest(self) -> None:
        manifest = {
            "schema_version": 1,
            "max_events": self.max_events,
            "windows": self.windows,
        }
        temporary = self.manifest_path.with_suffix(".json.tmp")
        with open(temporary, "w") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")
        os.replace(temporary, self.manifest_path)
