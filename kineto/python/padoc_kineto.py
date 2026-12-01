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
import os
import socket
import time
from pathlib import Path

__all__ = ["load", "export_padoc", "trace_handler"]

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
    lib.padoc_kineto_register()
    _library = lib


def export_padoc(
    prof,
    path: str | os.PathLike[str],
    zstd_level: int = 3,
    chrome_trace: str | os.PathLike[str] | None = None,
) -> None:
    """Compress the profile collected by ``prof`` into a PADOC artifact.

    ``prof`` is a stopped ``torch.profiler.profile``; with a schedule, the most
    recent cycle is exported. ``path`` must not exist yet.

    PyTorch allows a profile to be saved only once, so this cannot be combined
    with ``prof.export_chrome_trace``. To get both outputs from one profile,
    pass ``chrome_trace``: Kineto's own Chrome trace JSON is then written to
    that path during the same save.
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
