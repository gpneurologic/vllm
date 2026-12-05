# SPDX-License-Identifier: Apache-2.0
"""Decode step timeline: where the GPU waits (VLLM_DS41_STEP_TRACE=start,steps[,every]).

For `steps` consecutive execute_model calls from call number `start` (and again every `every`
calls when given), every rank records the host time and an XPU event at each boundary of a
step: execute_model entry and exit, the start of each breakable-graph replay and the end of
each of its segments (graph submits and eager segments by function name, with the segment
index), sample_tokens entry and exit, and speculator.propose entry and exit. A window opens
with a synchronize, so its anchor event runs on an idle GPU at a known host time; it is
resolved (synchronize, elapsed times) at the first execute_model call after its last step.
The torch profiler cannot be used here: it hangs graph replays on XPU.

Reading the marks: an event recorded at host time h completes on the GPU at g, once all work
queued before it is done (g is on the host clock: anchor time + elapsed GPU time). If g is
close to h, the GPU had nothing left to do when the host got there: it was waiting for the
host. Along a step, t_i = max(g_i, h_i) is when both sides are past mark i; the interval from
mark i-1 to mark i adds t_i - t_(i-1) to the step, counted as GPU-bound if g_i > h_i + eps
(the GPU was still working when the host arrived) and host-bound otherwise (the GPU sat idle
for at least part of it).

Each rank appends one JSON line per window to
VLLM_DS41_STEP_TRACE_DIR (/bench/logs)/steptrace-<VLLM_DS41_STEP_TRACE_TAG>-r<rank>.jsonl;
rank 0 also logs a summary per window. Times in the file are ms from the window's anchor.
Off unless the variable is set. Do not combine with VLLM_DS41_STREAM_TIMING=3 (both wrap the
breakable-graph replay).
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_SPEC = os.environ.get("VLLM_DS41_STEP_TRACE", "")
_TAG = os.environ.get("VLLM_DS41_STEP_TRACE_TAG", "trace")
_DIR = os.environ.get("VLLM_DS41_STEP_TRACE_DIR", "/bench/logs")
_EPS = float(os.environ.get("VLLM_DS41_STEP_TRACE_EPS_US", "30")) / 1e6
# VLLM_DS41_STEP_TRACE_SEGS=K: inside a replay, mark only a block of K segments that moves on by K
# each replay (plus the Engram lookup and the last segment), so a window samples every segment
# at a small cost: a mark costs ~50 us of host time in the server and some GPU time too. A mark
# that ends unmarked segments is labelled span>NAME@i. 0 (default) marks every segment.
_SEGS = int(os.environ.get("VLLM_DS41_STEP_TRACE_SEGS", "0") or 0)


class _T:
    start = 0
    steps = 0
    every = 0
    on = False
    n = 0  # real execute_model calls seen
    window = 0
    anchor = None  # (host time, event)
    marks: list = []  # current step: [label, host time, event]
    cur: dict = {}
    done: list = []  # finished steps of this window
    mark_cost = 0.0
    mark_n = 0
    rank = None
    segnames: dict = {}  # segments per replay -> their names


def _rank() -> int:
    if _T.rank is None:
        _T.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return _T.rank


def _mark(label: str) -> None:
    if not _T.on:
        return
    h = time.perf_counter()
    ev = torch.xpu.Event(enable_timing=True)
    ev.record()
    _T.marks.append((label, h, ev))
    _T.mark_cost += time.perf_counter() - h
    _T.mark_n += 1


def _open_window() -> None:
    torch.xpu.synchronize()
    h0 = time.perf_counter()
    ev0 = torch.xpu.Event(enable_timing=True)
    ev0.record()
    _T.anchor = (h0, ev0)
    _T.on = True
    _T.marks, _T.done = [], []
    _T.mark_cost, _T.mark_n = 0.0, 0


def _close_window() -> None:
    _T.on = False
    torch.xpu.synchronize()
    h0, ev0 = _T.anchor
    steps = []
    for st in _T.done:
        m = [[lab, round((h - h0) * 1e3, 4), round(ev0.elapsed_time(ev), 4)]
             for lab, h, ev in st["marks"]]
        steps.append({"ntok": st["ntok"], "nreq": st["nreq"], "m": m})
    rec = {"tag": _TAG, "rank": _rank(), "window": _T.window, "eps_us": _EPS * 1e6,
           "segs_mode": _SEGS, "segnames": {str(k): v for k, v in _T.segnames.items()},
           "anchor_abs": h0,  # perf_counter (CLOCK_MONOTONIC, same on every rank) at the anchor
           "mark_cost_us": _T.mark_cost / max(_T.mark_n, 1) * 1e6, "steps": steps}
    try:
        path = os.path.join(_DIR, f"steptrace-{_TAG}-r{_rank()}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError as e:
        logger.warning("step trace: cannot write %s", e)
    if _rank() == 0:
        logger.info("step trace window %d: %s", _T.window, summary(rec))
    _T.window += 1
    _T.marks, _T.done, _T.anchor = [], [], None


# An interval is named after the mark that ends it.
_SPECIAL = {"exec_start": "between steps", "exec_end": "execute_model tail",
            "sample_start": "execute->sample gap", "propose_start": "sampling",
            "propose_end": "draft (propose)", "sample_end": "sample_tokens tail"}


def _group(label: str, in_draft: bool) -> str:
    if label in _SPECIAL:
        return _SPECIAL[label]
    base = label.split("@", 1)[0]
    if base.startswith("span>"):
        base = "unmarked segments"
    elif base.startswith("replay") and base.endswith("_start"):
        base = "prepare inputs"
    return ("draft: " + base) if in_draft else base


def analyze(steps: list, eps_ms: float) -> dict:
    """Critical-path split per interval label over decode steps (ms per step)."""
    tot: dict = defaultdict(lambda: [0.0, 0.0, 0])  # label -> [gpu-bound, host-bound, count]
    wall = 0.0
    n = 0
    for st in steps:
        m = st["m"]
        if len(m) < 2:
            continue
        n += 1
        in_draft = False
        t_prev = max(m[0][1], m[0][2])
        for lab, h, g in m[1:]:
            t = max(g, h)
            d = t - t_prev
            t_prev = t
            key = _group(lab, in_draft)
            if lab == "propose_start":
                in_draft = True
            elif lab == "propose_end":
                in_draft = False
            e = tot[key]
            if g > h + eps_ms:
                e[0] += d
            else:
                e[1] += d
            e[2] += 1
        wall += t_prev - max(m[0][1], m[0][2])
    if not n:
        return {"steps": 0}
    rows = {k: (v[0] / n, v[1] / n, v[2] / n) for k, v in tot.items()}
    return {"steps": n, "wall": wall / n, "gpu": sum(r[0] for r in rows.values()),
            "host": sum(r[1] for r in rows.values()), "rows": rows}


def summary(rec: dict) -> str:
    dec = [s for s in rec["steps"] if 0 < s["ntok"] <= 8]
    a = analyze(dec, rec["eps_us"] / 1e3)
    if not a["steps"]:
        return "no decode steps"
    nreq = sorted({s["nreq"] for s in dec})
    ntok = sorted({s["ntok"] for s in dec})
    rows = sorted(a["rows"].items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
    body = ", ".join("%s %.2f/%.2f" % (k, g, h) for k, (g, h, _) in rows[:12])
    return ("%d decode steps (requests %s, tokens %s), %.2f ms per step: GPU-bound %.2f, "
            "host-bound %.2f; mark cost %.1f us; by interval (GPU-bound/host-bound ms): %s"
            % (a["steps"], nreq, ntok, a["wall"], a["gpu"], a["host"], rec["mark_cost_us"], body))


def install() -> None:
    if not _SPEC:
        return
    parts = [int(x) for x in _SPEC.split(",") if x.strip()]
    _T.start = parts[0]
    _T.steps = parts[1] if len(parts) > 1 else 30
    _T.every = parts[2] if len(parts) > 2 else 0

    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as C
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as R

    if getattr(C.replay, "_ds41_trace", False):
        return
    names: dict = {}

    def name_of(r) -> str:
        k = id(r)
        if k not in names:
            nm = "eager"
            for c in getattr(r, "__closure__", None) or ():
                f = c.cell_contents
                if callable(f) and hasattr(f, "__name__") and f.__name__ != "<lambda>":
                    nm = f.__name__
                    break
            names[k] = nm
        return names[k]

    orig_replay = C.replay
    plan: dict = {}  # id(capture) -> (segment names, always-marked indices)
    rot: dict = defaultdict(int)  # segments per replay -> replays traced

    def replay(self) -> None:
        if not _T.on:
            return orig_replay(self)
        segs = self.segments
        n = len(segs)
        _mark("replay%d_start" % n)
        k = id(self)
        if k not in plan:
            nm = ["graph" if getattr(r, "__self__", None) is not None else name_of(r) for r in segs]
            always = {n - 1}
            for i, x in enumerate(nm):
                if x == "lookup_all":
                    always.update((i - 1, i))
            plan[k] = (nm, always)
            _T.segnames[n] = nm
        nm, always = plan[k]
        if _SEGS <= 0:
            for i, r in enumerate(segs):
                r()
                _mark("%s@%d" % (nm[i], i))
            return
        s = (rot[n] * _SEGS) % n
        rot[n] += 1
        prev = True  # the replay start is marked
        for i, r in enumerate(segs):
            r()
            want = s - 1 <= i < s + _SEGS or i in always
            if want:
                _mark(("%s@%d" if prev else "span>%s@%d") % (nm[i], i))
            prev = want

    replay._ds41_trace = True
    C.replay = replay

    orig_exec = R.execute_model

    def execute_model(self, scheduler_output, *a, **kw):
        if kw.get("dummy_run") or kw.get("is_profile") or (len(a) > 1 and a[1]):
            return orig_exec(self, scheduler_output, *a, **kw)
        _T.n += 1
        if _T.on:
            _mark("exec_start")
            _T.done.append({**_T.cur, "marks": _T.marks})
            _T.marks = [_T.marks[-1]]
            if len(_T.done) >= _T.steps:
                _close_window()
        elif _T.n == _T.start or (_T.every and _T.n > _T.start
                                  and (_T.n - _T.start) % _T.every == 0):
            _open_window()
            _mark("exec_start")
        if _T.on:
            _T.cur = {"ntok": int(getattr(scheduler_output, "total_num_scheduled_tokens", -1)),
                      "nreq": len(getattr(scheduler_output, "num_scheduled_tokens", {}) or {})}
        try:
            return orig_exec(self, scheduler_output, *a, **kw)
        finally:
            _mark("exec_end")

    orig_sample = R.sample_tokens

    def sample_tokens(self, *a, **kw):
        _mark("sample_start")
        spec = getattr(self, "speculator", None)
        if spec is not None and not getattr(spec, "_ds41_trace", False):
            orig_propose = spec.propose

            def propose(*pa, **pkw):
                _mark("propose_start")
                try:
                    return orig_propose(*pa, **pkw)
                finally:
                    _mark("propose_end")

            spec.propose = propose
            spec._ds41_trace = True
        try:
            return orig_sample(self, *a, **kw)
        finally:
            _mark("sample_end")

    R.execute_model = execute_model
    R.sample_tokens = sample_tokens
    logger.info("step trace on: %d steps from execute_model call %d, every %d, segments %s; "
                "files %s", _T.steps, _T.start, _T.every, _SEGS or "all",
                os.path.join(_DIR, f"steptrace-{_TAG}-r*.jsonl"))
