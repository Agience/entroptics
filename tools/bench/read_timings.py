"""Wall time and peak memory of the Entroptics reads against frame shape.

Three measurements, each over a seeded frame (T ordered rows, F features):

    aperture    Aperture(W).geometry -- the batch front door and its frame read
    projection  Projection(W).read() -- the full projection record
    stream      Aperture() + update(frame) -- the per-frame accumulate of the streaming
                operator, one timing per frame

Each batch cell is timed ``--reps`` times after one warm-up; the stream is timed per frame
over ``--frames`` frames after ``--warmup`` frames.  The report gives the median and the 95th
percentile, and the peak memory of one further untimed run (tracemalloc for numpy, the CUDA
allocator for torch on a GPU).  The header names the entroptics release and the commit the
package was imported from, so each number carries what it measured.

    python tools/bench/read_timings.py                     # numpy, the default grid
    python tools/bench/read_timings.py --backend torch     # torch on CUDA; refuses without a GPU
    python tools/bench/read_timings.py --json out.jsonl    # also write one JSON row per cell

The frame is a seeded Gaussian screen with one sinusoidal mode across the features, so every
read has a resolved mode to find.  Each cell runs in its own child process under an
address-space cap (``--mem-cap``, 6 GiB by default), so one read cannot take a shared machine's
memory.  Nothing is skipped: a cell that fails or goes over the cap prints a FAILED row with
the reason, and the run exits 3.  The header and the last line give the machine's load averages.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

DEFAULT_T = (1000, 10000, 100000)
DEFAULT_F = (16, 64, 256)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def frame(T: int, F: int, seed: int) -> np.ndarray:
    """A (T, F) screen: unit Gaussian noise plus one sinusoid carried by every feature."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)[:, None]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, F))
    return rng.standard_normal((T, F)) + 0.5 * np.sin(2.0 * np.pi * t / 64.0 + phase)


def release_of(module) -> str:
    """The release of the checkout the module was imported from, read from its pyproject.toml.
    ``entroptics.__version__`` comes from the installed distribution, which a source import on
    PYTHONPATH does not replace, so it can name another release than the code being timed."""
    import tomllib
    top = subprocess.run(["git", "-C", str(Path(module.__file__).resolve().parent), "rev-parse",
                          "--show-toplevel"], capture_output=True, text=True, check=True).stdout
    with open(Path(top.strip()) / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]["version"]


def commit_of(module) -> str:
    """The git commit the module was imported from, or a refusal when it is not in a checkout."""
    here = Path(module.__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit("read_timings: entroptics is not imported from a git checkout (%s); the commit "
                 "measured cannot be named. Run with PYTHONPATH=src from a checkout." % e)
    return sha + ("-dirty" if dirty else "")


class Backend:
    def __init__(self, name: str):
        self.name = name
        self.torch = None
        if name == "torch":
            import torch
            if not torch.cuda.is_available():
                sys.exit("read_timings: --backend torch needs a CUDA device and none is available")
            self.torch = torch
            self.device = torch.device("cuda")

    def put(self, W: np.ndarray):
        return W if self.torch is None else self.torch.as_tensor(W, device=self.device)

    def sync(self):
        if self.torch is not None:
            self.torch.cuda.synchronize()

    def peak_begin(self):
        gc.collect()
        if self.torch is None:
            tracemalloc.start()
            tracemalloc.reset_peak()
        else:
            self.sync()
            self.torch.cuda.reset_peak_memory_stats()
            self._base = self.torch.cuda.memory_allocated()

    def peak_end(self) -> int:
        if self.torch is None:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return int(peak)
        self.sync()
        return int(self.torch.cuda.max_memory_allocated() - self._base)


def stats(samples_s: list) -> dict:
    a = np.asarray(samples_s, dtype=float)
    return {"n": int(a.size), "median_s": float(np.median(a)), "p95_s": float(np.percentile(a, 95))}


def batch_cell(be: Backend, what: str, T: int, F: int, reps: int, seed: int) -> dict:
    from entroptics import Aperture, Projection
    W = be.put(frame(T, F, seed))

    def run():
        if what == "aperture":
            return Aperture(W).geometry
        return Projection(W).read()

    run()                                        # warm-up: imports, BLAS pools, CUDA context
    be.sync()
    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        run()
        be.sync()
        times.append(time.perf_counter() - t0)
    be.peak_begin()
    run()
    peak = be.peak_end()
    return {"read": what, "T": T, "F": F, **stats(times), "peak_bytes": peak}


def stream_cell(be: Backend, F: int, warmup: int, frames: int, seed: int) -> dict:
    from entroptics import Aperture
    rows = be.put(frame(warmup + frames, F, seed))
    a = Aperture()
    for i in range(warmup):
        a.update(rows[i])
    be.sync()
    times = []
    for i in range(warmup, warmup + frames):
        t0 = time.perf_counter()
        a.update(rows[i])
        be.sync()
        times.append(time.perf_counter() - t0)
    be.peak_begin()
    for i in range(warmup):                      # the same number of frames again, untimed
        a.update(rows[i])
    peak = be.peak_end()
    return {"read": "stream", "T": warmup + frames, "F": F, **stats(times), "peak_bytes": peak,
            "kept_frames": int(a.W.shape[0])}


def human(s: float) -> str:
    return "%.3g s" % s if s >= 1 else ("%.3g ms" % (s * 1e3) if s >= 1e-3 else "%.3g us" % (s * 1e6))


def mib(b: int) -> str:
    return "%.1f MiB" % (b / 2 ** 20)


def run_cell(args) -> dict:
    """One cell, in this process: the child side of :func:`spawn`."""
    what, T, F = args.cell.split(":")
    be = Backend(args.backend)
    if what == "stream":
        return stream_cell(be, int(F), args.warmup, args.frames, args.seed)
    return batch_cell(be, what, int(T), int(F), args.reps, args.seed)


def spawn(args, what: str, T: int, F: int) -> dict:
    """One cell in a child process under an address-space cap, so a read whose memory grows
    past the cap fails in its own process instead of taking the shared machine's memory.  A
    cell that dies is returned as a row saying so, never dropped."""
    cmd = [sys.executable, __file__, "--cell", "%s:%d:%d" % (what, T, F),
           "--backend", args.backend, "--reps", str(args.reps), "--frames", str(args.frames),
           "--warmup", str(args.warmup), "--seed", str(args.seed)]
    cap = int(args.mem_cap * 2 ** 30)

    def limit():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    out = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=limit if cap else None)
    if out.returncode == 0:
        return json.loads(out.stdout.strip().splitlines()[-1])
    tail = (out.stderr.strip().splitlines() or ["exit %d" % out.returncode])[-1]
    over = "MemoryError" in out.stderr or "Unable to allocate" in out.stderr
    return {"read": what, "T": T, "F": F, "failed": ("over the %g GiB cap: " % args.mem_cap
                                                     if over else "") + tail[:200]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    p.add_argument("--T", type=int, nargs="+", default=list(DEFAULT_T))
    p.add_argument("--F", type=int, nargs="+", default=list(DEFAULT_F))
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--frames", type=int, default=2000, help="timed stream frames per F")
    p.add_argument("--warmup", type=int, default=1000, help="stream frames before timing")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mem-cap", type=float, default=6.0,
                   help="address-space cap per cell in GiB (POSIX); 0 for none, as CUDA needs")
    p.add_argument("--json", type=Path, help="also write one JSON row per cell here")
    p.add_argument("--cell", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.cell:
        print(json.dumps(run_cell(args)), flush=True)
        return 0
    if args.mem_cap and os.name != "posix":
        sys.exit("read_timings: the per-cell memory cap needs a POSIX system; pass --mem-cap 0 "
                 "to run without it")

    import entroptics
    be = Backend(args.backend)
    head = {
        "commit": commit_of(entroptics),
        "entroptics": release_of(entroptics),
        "backend": args.backend + ("" if be.torch is None else
                                   " %s on %s" % (be.torch.__version__,
                                                  be.torch.cuda.get_device_name(0))),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "cpu": "%s, %d logical" % (platform.machine(), os.cpu_count() or 0),
        "threads": {k: os.environ.get(k, "unset") for k in THREAD_VARS},
        "reps": args.reps, "seed": args.seed, "mem_cap_gib": args.mem_cap,
        "load_before": load(),
    }
    print("# " + json.dumps(head), flush=True)
    cells = [(w, T, F) for w in ("aperture", "projection") for F in args.F for T in args.T]
    cells += [("stream", args.warmup + args.frames, F) for F in args.F]
    rows = []
    for what, T, F in cells:
        r = spawn(args, what, T, F)
        rows.append(r)
        label = "%-10s T=%-6d F=%-3d" % (what, T, F)
        if "failed" in r:
            print("%s FAILED %s" % (label, r["failed"]), flush=True)
        else:
            print("%s %smedian %-9s p95 %-9s peak %s%s" % (
                label, "per frame " if what == "stream" else "", human(r["median_s"]),
                human(r["p95_s"]), mib(r["peak_bytes"]),
                " (window kept %d frames)" % r["kept_frames"] if what == "stream" else ""),
                  flush=True)
    print("# load_after " + json.dumps(load()), flush=True)
    if args.json:
        with args.json.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({**head, **r}) + "\n")
    failed = sum("failed" in r for r in rows)
    if failed:
        print("read_timings: %d of %d cells did not complete" % (failed, len(rows)),
              file=sys.stderr)
    return 3 if failed else 0


def load() -> list:
    """The 1, 5 and 15 minute load averages, so a reader can see what else the machine ran."""
    return [round(v, 2) for v in os.getloadavg()] if hasattr(os, "getloadavg") else []


if __name__ == "__main__":
    raise SystemExit(main())
