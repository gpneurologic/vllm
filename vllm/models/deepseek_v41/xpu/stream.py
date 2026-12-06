# SPDX-License-Identifier: Apache-2.0
"""Streamed routed experts for DeepSeek V4.1 on XPU (full FP4 model).

The experts come from the repacked file (tools/ds41_repack.py): one 4 KiB
aligned block per expert, so a cache miss is one O_DIRECT read. Each TP rank
keeps a device pool of fixed-size slots (global LRU over all layers) and a
slot table [layers, experts] (int32, -1 = not resident) that the decode kernel
(fp4_moe.moe_decode_fp4) reads, so the kernel needs no host data.

Misses are read by a thread pool into pinned host staging buffers and copied to
their slots on a separate copy stream; the compute stream waits only for the
copies of the layer it is about to run. `prefetch()` queues low-priority reads
(demand reads go first; prefetches not yet started are dropped when a newer
prefetch round replaces them).

Settings:
  VLLM_DS41_STREAM_DIR      folder with layout.json + experts_fp4.bin (on = set)
  VLLM_DS41_STREAM_SLOTS    slots per layer on this rank (on average; the LRU
                            is global), total = slots * layers; counted in whole
                            experts (an expert-sliced folder gets slices * that)
                            (0 / unset: size from VLLM_DS41_STREAM_GB)
  VLLM_DS41_STREAM_GB       pool size in GiB per rank (default 16)
  VLLM_DS41_READ_THREADS    reader threads (default 8 with skip/step mode, else 16)
  VLLM_DS41_P2P             1 (default): drives read straight into VRAM staging via the
                            p2pvram module (host staging if it is not loaded); 0 = host
  VLLM_DS41_STAGING         pinned staging buffers (default 32, ~18.8 MB each)
  VLLM_DS41_STREAM_MIRRORS  comma list of "<folder>:<weight>" copies of the
                            expert file on other drives, e.g.
                            "/g/ds41-experts:1" with the main file weight
                            VLLM_DS41_STREAM_WEIGHT (default 3): experts are
                            spread over the files in proportion, piece by
                            piece within each expert (with READ_PIECES a
                            multiple of the weight sum), so all drives read
                            each miss at once.

Expert-sliced folders (tools/ds41_split_experts.py, layout.json "slices" = TP size): every
expert is cut along its intermediate dimension into one slice per rank (gate/up rows and the
down projection's superblock columns, no requantization). Each rank then streams slice <rank>
of all experts and runs every routed pair on it; the all-reduce that already follows the MoE
adds the slices up. Keys stay (layer, expert); a slot holds one slice. The cards do equal
expert work in every layer instead of waiting for the one whose whole experts were routed
most (~1.7 ms per decode step on real routing, 2026-12-05). Measured 2026-12-06 (phase 29,
with batched step housekeeping): one chat decodes ~5% faster (-3..+10% per test), two chats the
same, prefill ~22% slower (3x the expert launches and reads per card: 60k-token prompt 71 s vs
58 s), so production keeps whole experts. Sliced mode triples the per-card step housekeeping;
it was host-bound until that was batched (VLLM_DS41_STEP_EVERY / STEP_BATCH_PUSH).
"""
from __future__ import annotations

import ctypes
import heapq
import json
import mmap
import os
import sys
import threading
import time
from collections import OrderedDict, deque

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

STREAM_DIR = os.environ.get("VLLM_DS41_STREAM_DIR")
# VLLM_DS41_STREAM_TIMING=1: host time per streamed MoE call (routing sync,
# ensure, kernel launch); =2 also syncs after the kernel (GPU time; slower).
TIMING = int(os.environ.get("VLLM_DS41_STREAM_TIMING", "0") or 0)
# Speed what-if (garbage weights!): background reads skip the disk and the host copy
# and take piece_bytes / (GB/s / reader threads), e.g. 35 to emulate NVMe->VRAM P2P.
_FAKE_GBPS = float(os.environ.get("VLLM_DS41_FAKE_READ_GBPS", "0") or 0)
# Host RAM what-if: VLLM_DS41_MALLOC_TRIM=1 asks glibc to return freed heap memory to the
# OS (malloc_trim) at stream init and at each 30 s stats line, logging RssAnon before/after.
_TRIM = os.environ.get("VLLM_DS41_MALLOC_TRIM", "0") == "1"


def _rss_anon_mib() -> int:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def _malloc_trim(tag: str) -> None:
    if not _TRIM:
        return
    import ctypes

    before = _rss_anon_mib()
    t = time.perf_counter()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    logger.info("malloc_trim (%s): RssAnon %d -> %d MiB in %.2f s", tag, before,
                _rss_anon_mib(), time.perf_counter() - t)
    _dump_cpu_objects(tag)


_DUMPS = int(os.environ.get("VLLM_DS41_CPU_TENSORS", "0") or 0)


def _dump_cpu_objects(tag: str) -> None:
    """VLLM_DS41_CPU_TENSORS=N: at the first N trim points, log the largest live CPU torch
    storages and numpy arrays owning memory (what holds the worker's host RAM)."""
    global _DUMPS
    if _DUMPS <= 0:
        return
    _DUMPS -= 1
    import gc

    import numpy as np

    t = time.perf_counter()
    stor: dict = {}
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and o.device.type == "cpu":
                s = o.untyped_storage()
                k = s.data_ptr()
                if k and k not in stor:
                    stor[k] = (s.nbytes(), f"tensor {tuple(o.shape)} {o.dtype}"
                               f"{' pinned' if o.is_pinned() else ''}")
            elif isinstance(o, np.ndarray) and o.flags.owndata and not isinstance(o, np.memmap):
                k = o.ctypes.data
                if k and k not in stor:
                    stor[k] = (o.nbytes, f"numpy {o.shape} {o.dtype}")
        except Exception:  # noqa: BLE001
            continue
    items = sorted(stor.values(), key=lambda x: -x[0])
    total = sum(n for n, _ in items)
    logger.info("cpu objects (%s): %d storages, %.0f MiB total, top: %s (scan %.1f s)", tag,
                len(items), total / 2**20,
                "; ".join(f"{n / 2**20:.0f} MiB {d}" for n, d in items[:12]),
                time.perf_counter() - t)


_C_READER_SRC = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <string.h>
#include <unistd.h>
/* Read n bytes at off (O_DIRECT, 4 KiB-rounded) into bounce, then copy them to dst.
   Called through ctypes, so the whole piece runs without the Python GIL.
   Returns 0, or -errno / -EIO on a short read. */
int ds41_read_piece(int fd, long off, long n, char *bounce, char *dst) {
    long want = (n + 4095) & ~4095L, got = 0;
    while (got < want) {
        ssize_t r = pread(fd, bounce + got, want - got, off + got);
        if (r < 0) { if (errno == EINTR) continue; return -errno; }
        if (r == 0) return -EIO;
        got += r;
    }
    memcpy(dst, bounce, n);
    return 0;
}
"""


def _build_c_reader():
    """Compile the GIL-free piece reader once per process (gcc in the image);
    None if that fails (the Python reader is used then)."""
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix="ds41_cread_")
    src, so = os.path.join(d, "r.c"), os.path.join(d, "r.so")
    try:
        open(src, "w").write(_C_READER_SRC)
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, src], check=True,
                       capture_output=True, timeout=60)
        lib = ctypes.CDLL(so)
        fn = lib.ds41_read_piece
        fn.argtypes = [ctypes.c_int, ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        return fn
    except Exception as ex:  # noqa: BLE001
        logger.warning("DeepSeek V4.1 stream: C reader unavailable (%s), using the Python reader", ex)
        return None


def enabled() -> bool:
    return bool(STREAM_DIR)


_SLICES: list = []


def slices() -> int:
    """Slices per expert in VLLM_DS41_STREAM_DIR (1 = whole experts, split over the ranks by
    expert id; S = every rank streams its 1/S slice of every expert)."""
    if not _SLICES:
        n = 1
        if STREAM_DIR:
            n = int(json.load(open(os.path.join(STREAM_DIR, "layout.json"))).get("slices", 1))
        _SLICES.append(n)
    return _SLICES[0]


class _Staging:
    """Pinned host buffers (4 KiB aligned for O_DIRECT), reused once the copy
    that read from them has finished."""

    def __init__(self, n: int, nbytes: int):
        self.nbytes = nbytes
        self.free: list[int] = list(range(n))
        self.bufs: list[torch.Tensor] = []
        self.views: list[memoryview] = []
        self.pending: dict[int, torch.Event] = {}
        self.pinned = True
        for _ in range(n):
            try:
                t = torch.empty(nbytes + 4096, dtype=torch.uint8, pin_memory=True)
            except Exception as e:  # noqa: BLE001
                if self.pinned:
                    logger.warning("DeepSeek V4.1 stream: pinned host memory failed (%s); "
                                   "using pageable buffers", e)
                self.pinned = False
                t = torch.frombuffer(mmap.mmap(-1, nbytes + 4096), dtype=torch.uint8)
            pad = (-t.data_ptr()) % 4096
            t = t[pad: pad + nbytes]
            self.bufs.append(t)
            self.views.append(memoryview(t.numpy()))
        self.cv = threading.Condition()

    def get(self) -> int:
        with self.cv:
            while not self.free:
                self._reclaim(block=True)
            return self.free.pop()

    def _reclaim(self, block: bool) -> None:
        done = [i for i, ev in self.pending.items() if ev.query()]
        if not done and block and self.pending:
            i, ev = next(iter(self.pending.items()))
            ev.synchronize()
            done = [i]
        for i in done:
            del self.pending[i]
            self.free.append(i)

    def release_after(self, i: int, ev: torch.Event) -> None:
        with self.cv:
            self.pending[i] = ev

    def release(self, i: int) -> None:
        with self.cv:
            self.free.append(i)


class StreamCache:
    _instance: "StreamCache | None" = None

    @classmethod
    def get(cls, device, n_layers: int) -> "StreamCache":
        if cls._instance is None:
            cls._instance = cls(STREAM_DIR, device, n_layers)
        return cls._instance

    def __init__(self, folder: str, device, n_layers: int):
        self.lay = json.load(open(os.path.join(folder, "layout.json")))
        self.E = self.lay["experts"]
        self.L = n_layers
        self.block = self.lay["block_bytes"]
        self.raw = self.lay["raw_bytes"]
        # Expert-sliced folder: this rank reads slice <rank> of each expert, at
        # ((layer * E + e) * S + rank) * block (see the module docstring).
        self.S = int(self.lay.get("slices", 1))
        self.rank = 0
        if self.S > 1:
            from vllm.distributed import (get_tensor_model_parallel_rank,
                                          get_tensor_model_parallel_world_size)

            tp = get_tensor_model_parallel_world_size()
            if tp != self.S:
                raise RuntimeError(f"DeepSeek V4.1 stream: {folder} holds {self.S} slices per "
                                   f"expert, but tensor parallel size is {tp}")
            self.rank = get_tensor_model_parallel_rank()
        self.device = device
        path = os.path.join(folder, self.lay.get("file", "experts_fp4.bin"))
        files = [(path, int(os.environ.get("VLLM_DS41_STREAM_WEIGHT", "3")))]
        for m in filter(None, os.environ.get("VLLM_DS41_STREAM_MIRRORS", "").split(",")):
            d, _, wt = m.rpartition(":")
            files.append((os.path.join(d, self.lay.get("file", "experts_fp4.bin")), int(wt)))
        self.fds = [os.open(p, os.O_RDONLY | os.O_DIRECT) for p, _ in files]
        # Reader threads need the GIL after each read returns; the main thread holds it while it
        # launches kernels and only hands it over every switch interval (default 5 ms).
        si = os.environ.get("VLLM_DS41_SWITCH_INTERVAL")
        if si:
            sys.setswitchinterval(float(si))
        # expert index -> file: smooth weighted round-robin over the files
        # (weights 3,1 -> 0,0,1,0), so neighbouring experts use different drives
        wts = [wt for _, wt in files]
        cur = [0] * len(files)
        self.pattern = []
        for _ in range(sum(wts)):
            cur = [c + w for c, w in zip(cur, wts)]
            j = max(range(len(files)), key=lambda i: cur[i])
            cur[j] -= sum(wts)
            self.pattern.append(j)
        self.fd = self.fds[0]
        slots = int(os.environ.get("VLLM_DS41_STREAM_SLOTS", "0") or 0)
        if slots > 0:
            n_slots = slots * n_layers * self.S  # whole-expert count; slots hold slices
        else:
            gb = float(os.environ.get("VLLM_DS41_STREAM_GB", "16"))
            n_slots = int(gb * 2**30) // self.raw
        self.n_slots = n_slots
        # Slots hold raw_bytes (the 4 KiB padding is not copied).
        self.pool = torch.empty(n_slots, self.raw, dtype=torch.uint8, device=device)
        self.slot_cpu = torch.full((n_layers, self.E), -1, dtype=torch.int32)
        self.slot_dev = torch.full((n_layers, self.E), -1, dtype=torch.int32, device=device)
        self.lru: OrderedDict = OrderedDict()   # (layer, e) -> slot
        self._dirty: set = set()                # layers whose slot row changed
        self.free_slots = list(range(n_slots - 1, -1, -1))
        self.inflight: dict = {}                # (layer, e) -> _Fetch
        self._zombies: list = []                # cancelled fetches still holding a buffer
        self.copy_stream = torch.xpu.Stream(device)
        # Step mode (VLLM_DS41_STEP_MISS=1, plan v2 Stage 1-lite): decode layers never wait
        # for the host; see the "step mode" section below.
        # Default on since 2026-11-27 (30-min stress test clean, owner tags 0; +10% over full skip,
        # makes DSpark pay: 32.2 vs 24.5 tok/s). Only with skipping on (VLLM_DS41_SKIP_MISS=0 = plain).
        self.step_mode = (os.environ.get("VLLM_DS41_STEP_MISS", "1") == "1"
                          and os.environ.get("VLLM_DS41_SKIP_MISS", "1") == "1")
        self.step_noinstall = os.environ.get("VLLM_DS41_STEP_NOINSTALL", "0") == "1"
        self.step_heavy = float(os.environ.get("VLLM_DS41_SKIP_MAX_FRAC", "0.15") or 0)
        self.step_reserve = int(os.environ.get("VLLM_DS41_STEP_RESERVE", str(8 * self.S)))
        # Housekeeping batches (see step_layer): run at every Nth MoE layer; changed table
        # rows pushed once per run, evictions / installs of a run share one event.
        self.step_every = max(1, int(os.environ.get("VLLM_DS41_STEP_EVERY", "4")))
        self.batch_push = os.environ.get("VLLM_DS41_STEP_BATCH_PUSH", "1") == "1"
        self._tabs: list = []           # [pinned [L, E] table, event or None] for whole pushes
        self._owner = None
        self._bad = None
        if os.environ.get("VLLM_DS41_STEP_MISS_CHECK", "0") == "1":
            self._owner = torch.full((n_slots,), -1, dtype=torch.int32, device=device)
            self._bad = torch.zeros(1, dtype=torch.int32, device=device)
        self._recs: list = []           # step-mode record groups
        self._cur = None                # open record group
        self.step_group = max(1, int(os.environ.get("VLLM_DS41_STEP_GROUP", "8")))
        self._st_calls = 0
        self._pending: deque = deque()  # records launched, not yet processed (launch order)
        self._quar: deque = deque()     # (slot, event): evicted, free once the event completed
        self._retry: deque = deque()    # (key, prio): background reads waiting for a staging buffer
        self._rows2: list = []          # [pinned row, event or None]
        self._landing: deque = deque()  # (key, slot, event): copy issued, table entry not yet
        self._landing_keys: set = set()
        self.step_twophase = os.environ.get("VLLM_DS41_STEP_TWOPHASE", "1") == "1"
        n_staging = int(os.environ.get("VLLM_DS41_STAGING", str(32 * self.S)))  # same bytes
        self.p2p = None
        if os.environ.get("VLLM_DS41_P2P", "1") == "1":
            self._setup_p2p(files, n_staging)
        self.staging = self.p2p_staging if self.p2p is not None else _Staging(n_staging, self.block)
        # VLLM_DS41_PREFILL_BYPASS=1 (P2P only): a long prefill step's misses run straight from
        # their VRAM staging buffer and are never installed in the cache. A 5k-token prompt
        # needs ~121 of a card's 128 experts in every layer, more than the cache holds, so
        # installing them evicted the cached experts of the layers still ahead (only ~12 of
        # 56 per layer still hit; 2026-12-04) and left the decode that follows a cache holding
        # just the last layers. Applies when a layer misses at least
        # VLLM_DS41_PREFILL_BYPASS_MIN experts (default 8; smaller steps install as before).
        self.bypass = (os.environ.get("VLLM_DS41_PREFILL_BYPASS", "0") == "1"
                       and self.p2p is not None)
        self.bypass_min = int(os.environ.get("VLLM_DS41_PREFILL_BYPASS_MIN", "8"))
        self._byp: dict = {}   # (layer, e) -> staging buffer of a landed bypassed miss
        if os.environ.get("VLLM_DS41_PREFILL_BYPASS", "0") == "1" and self.p2p is None:
            logger.warning("DeepSeek V4.1 stream: VLLM_DS41_PREFILL_BYPASS needs P2P; off")
        # Plain streaming waits on its reads and wants many threads (16: 17.7 vs 17.0 tok/s at 4);
        # skip/step modes read in the background, where fewer threads mean less CPU contention
        # on the 8 cores (full skip 24.3 -> 26.4 tok/s at 4). With background reads in 2 pieces,
        # 8 threads keep decode (28.1 vs 28.9 at 4) and give the best prefill (423/373/375 tok/s).
        bg_reads = self.step_mode or os.environ.get("VLLM_DS41_SKIP_MISS", "1") == "1"
        self.n_threads = int(os.environ.get("VLLM_DS41_READ_THREADS", "8" if bg_reads else "16"))
        # (slices: 3 pieces of ~1.1 MB, about the piece size of a whole expert's 8)
        n_pc = max(1, int(os.environ.get("VLLM_DS41_READ_PIECES", "8" if self.S == 1 else "3")))
        self.piece = ((self.raw + n_pc - 1) // n_pc + 4095) & ~4095
        self.pieces = [(p, min(self.piece, self.raw - p)) for p in range(0, self.raw, self.piece)]
        # Background reads (skip / step mode) use fewer, larger pieces, so a decode-time read
        # keeps only a few reader threads busy (less CPU contention with the host) while
        # demand reads (prefill) still spread over all threads (VLLM_DS41_BG_PIECES).
        n_bg = max(1, int(os.environ.get("VLLM_DS41_BG_PIECES", "2")))  # 8 threads x 2: best mix
        self.bg_piece = ((self.raw + n_bg - 1) // n_bg + 4095) & ~4095
        self.bg_pieces = [(p, min(self.bg_piece, self.raw - p))
                          for p in range(0, self.raw, self.bg_piece)]
        self.q: list = []                       # heap of (prio, seq, fetch, piece)
        self.qlock = threading.Condition()
        self.done_cv = threading.Condition()     # readers notify on each finished fetch
        self.seq = 0
        self.pf_round = 0
        self.stats = dict(hits=0, misses=0, pf_issued=0, pf_used=0, pf_dropped=0,
                          pf_hit=0, pf_wasted=0, read_bytes=0, wait_s=0.0, steps=0)
        self.pf_keys: set = set()               # installed by prefetch, not yet demanded
        self._last_log = time.time()
        self.in_decode = False                  # set by the async decode path (fetch timing)
        # Demand misses of at most this many experts (VLLM_DS41_SYNC_READ_MAX,
        # default 0 = off: no decode gain measured) are read by the calling
        # thread in one preadv (no thread-pool handoff): a lone decode miss
        # then costs about read + 0.1 ms instead of read + ~1.5 ms.
        self.sync_max = int(os.environ.get("VLLM_DS41_SYNC_READ_MAX", "0"))
        self._sync_mm = mmap.mmap(-1, (self.block + 4095) & ~4095) if self.sync_max > 0 else None
        self._sync_t = torch.frombuffer(self._sync_mm, dtype=torch.uint8) if self._sync_mm else None
        # How the main-thread read reaches VRAM: "mt" = 4-thread memmove into
        # pinned staging, then an async copy (workers run torch with 1 thread,
        # so torch's own host copy of 10 MB takes ~1 ms); "pageable" = copy
        # straight from the read buffer (driver-staged, synchronous).
        self.sync_copy = os.environ.get("VLLM_DS41_SYNC_COPY", "mt")
        self.sync_verify = os.environ.get("VLLM_DS41_SYNC_VERIFY") == "1"
        self._rows = None
        self._row_i = 0
        if os.environ.get("VLLM_DS41_ASYNC_ROWS", "1") == "1":
            try:
                self._rows = [torch.empty(self.E, dtype=torch.int32, pin_memory=True) for _ in range(64)]
            except RuntimeError:
                self._rows = None
        self._sync_pool = None
        if self.sync_max > 0 and self.sync_copy == "mt":
            from concurrent.futures import ThreadPoolExecutor
            self._sync_pool = ThreadPoolExecutor(4)
            self._sync_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._sync_mm))
            step = ((self.raw + 3) // 4 + 63) & ~63
            self._sync_jobs = [(o, min(step, self.raw - o)) for o in range(0, self.raw, step)]
        # VLLM_DS41_C_READER=1: each piece is read and copied by one C call (no GIL
        # between the read returning and the copy; see _C_READER_SRC).
        self._cread = _build_c_reader() if os.environ.get("VLLM_DS41_C_READER") == "1" else None
        # VLLM_DS41_NATIVE_READER=1: the reader threads are C threads (native_reader.py) that
        # never take the GIL; one Python thread reports finished fetches.
        self._nr = None
        self._nr_map: dict = {}  # native handle -> fetch not finished yet
        if os.environ.get("VLLM_DS41_NATIVE_READER", "0") == "1":
            if _FAKE_GBPS > 0:
                logger.warning("DeepSeek V4.1 stream: native reader ignored with fake reads")
            else:
                try:
                    from .native_reader import NativeReader
                    self._nr = NativeReader(self.n_threads, self.p2p,
                                            max(self.piece, self.bg_piece))
                except Exception as ex:  # noqa: BLE001
                    logger.warning("DeepSeek V4.1 stream: native reader unavailable (%s); "
                                   "using Python reader threads", ex)
        if self._nr is not None:
            threading.Thread(target=self._nr_completions, daemon=True).start()
        else:
            for _ in range(self.n_threads):
                threading.Thread(target=self._reader, daemon=True).start()
        logger.info("DeepSeek V4.1 expert streaming: %s, %d slots (%.1f per layer, %.1f GiB%s) "
                    "on %s, %d %sreader threads, %d %s staging buffers", ",".join(
                        f"{p}x{wt}" for p, wt in files), n_slots,
                    n_slots / n_layers, n_slots * self.raw / 2**30,
                    f", slice {self.rank} of {self.S} per expert" if self.S > 1 else "",
                    device, self.n_threads,
                    "native " if self._nr is not None else "",
                    len(self.staging.bufs), "pinned" if self.staging.pinned else "pageable")
        _malloc_trim("stream init")

    def _setup_p2p(self, files, n_staging: int) -> None:
        """NVMe -> VRAM reads (p2p.py, p2pvram kernel module): the staging buffers are
        slices of one VRAM buffer that the drives write into directly, and an install is
        a device-to-device copy into the slot. Falls back to host staging on any error."""
        from . import p2p

        if not p2p.available():
            logger.warning("DeepSeek V4.1 stream: VLLM_DS41_P2P=1 but /dev/p2pvram is missing "
                           "(load p2pvram.ko); using host staging")
            return
        if int(os.environ.get("VLLM_DS41_SYNC_READ_MAX", "0")) > 0:
            logger.warning("DeepSeek V4.1 stream: P2P does not cover the sync read path; "
                           "using host staging")
            return
        try:
            client = os.environ.get("VLLM_DS41_P2P_CLIENT") or p2p.nvme_bdf_of(files[0][0])
            if not client:
                raise RuntimeError(f"no NVMe device found for {files[0][0]}")
            stride = (self.block + 4095) & ~4095
            dev = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
            buf = p2p.P2PBuffer(dev, n_staging * stride, client)
        except Exception as e:  # noqa: BLE001
            logger.warning("DeepSeek V4.1 stream: P2P setup failed (%s); using host staging", e)
            return
        st = _Staging.__new__(_Staging)
        st.nbytes = self.block
        st.free = list(range(n_staging))
        st.bufs = [buf.tensor[i * stride: i * stride + self.block] for i in range(n_staging)]
        st.views = []
        st.pending = {}
        st.pinned = True           # installs are async (device-to-device) copies
        st.cv = threading.Condition()
        self.p2p, self.p2p_stride, self.p2p_staging = buf, stride, st

    # ------------------------------------------------------------- reader side
    # A fetch is split into pieces (VLLM_DS41_READ_PIECES, default 8) read by
    # different threads: a lone miss then uses the drive's parallelism
    # instead of one queue-depth-1 read. Each piece is read with O_DIRECT into
    # the thread's anonymous buffer (O_DIRECT cannot target the runtime's
    # pinned memory: EFAULT) and copied into the fetch's pinned staging
    # buffer. The staging buffer is taken when the fetch is submitted (main
    # thread); ensure() never has more fetches in flight than buffers.
    class _Fetch:
        __slots__ = ("key", "prio", "round", "done", "buf", "err", "started", "cancel", "left",
                     "installed", "t0", "t_start", "t_done", "bg", "pcs", "byp", "h")

        def __init__(self, key, prio, rnd, n):
            self.key, self.prio, self.round = key, prio, rnd
            self.done = threading.Event()
            self.buf = None
            self.err = None
            self.started = False
            self.cancel = False
            self.left = n
            self.installed = False
            self.t0 = time.perf_counter()
            self.t_start = self.t_done = 0.0
            self.bg = False
            self.pcs = None
            self.byp = False
            self.h = 0              # native reader handle

    def _gi(self, key) -> int:
        """Block index of this rank's copy of expert key = (layer, e) in the file."""
        return (key[0] * self.E + key[1]) * self.S + self.rank

    def _submit(self, key, prio: int, bg: bool = False):
        pcs = self.bg_pieces if bg else self.pieces
        f = self._Fetch(key, prio, self.pf_round, len(pcs))
        f.pcs = pcs
        f.bg = bg
        f.buf = self.staging.get()
        if self._nr is not None:
            gi = self._gi(key)
            fds, offs, lens, dsts = [], [], [], []
            for k, (p0, n) in enumerate(pcs):  # same striping as _reader
                fds.append(self.fds[self.pattern[(k + gi) % len(self.pattern)]])
                offs.append(gi * self.block + p0)
                if self.p2p is not None:
                    lens.append((n + 4095) & ~4095)
                    dsts.append(f.buf * self.p2p_stride + p0)
                else:
                    lens.append(n)
                    dsts.append(self.staging.bufs[f.buf].data_ptr() + p0)
            with self.qlock:  # _nr_completions looks fetches up under qlock
                f.h = self._nr.submit(prio, fds, offs, lens, dsts)
                self._nr_map[f.h] = f
            self.inflight[key] = f
            return f
        with self.qlock:
            for k in range(len(pcs)):
                self.seq += 1
                heapq.heappush(self.q, (prio, self.seq, f, k))
            self.qlock.notify_all()
        self.inflight[key] = f
        return f

    def _queued(self) -> list:
        """Fetches not finished yet that may still be cancellable (caller holds qlock)."""
        if self._nr is not None:
            return list(self._nr_map.values())
        return list({id(f): f for _, _, f, _ in self.q}.values())

    def _cancel_unstarted(self, f) -> bool:
        """Cancel f if none of its pieces has started (caller holds qlock)."""
        if f.cancel or f.started:
            return False
        if self._nr is None:
            f.cancel = True
            return True
        if not self._nr.cancel(f.h):
            return False
        f.cancel = True
        self._nr_map.pop(f.h, None)
        f.done.set()  # no completion will come; its buffer is free (no read was issued)
        return True

    def _nr_completions(self) -> None:
        """Native reader: hand finished fetches to Python (their events, done_cv)."""
        while True:
            done = self._nr.wait()
            for h, err, ts, td in done:
                with self.qlock:
                    f = self._nr_map.pop(h, None)
                if f is None:
                    continue
                f.started = True
                f.t_start, f.t_done = ts, td
                if err:
                    f.err = OSError(err, f"read failed at expert {f.key}: {os.strerror(err)}")
                f.done.set()
            with self.done_cv:
                self.done_cv.notify_all()

    def _reader(self) -> None:
        mm = mmap.mmap(-1, max(self.piece, self.bg_piece))
        mv = memoryview(mm)
        t = torch.frombuffer(mm, dtype=torch.uint8)
        cread = self._cread
        bounce = ctypes.addressof(ctypes.c_char.from_buffer(mm)) if cread is not None else 0
        while True:
            with self.qlock:
                while not self.q:
                    self.qlock.wait()
                _, _, f, k = heapq.heappop(self.q)
                if f.cancel:
                    f.left -= 1
                    if f.left == 0:
                        f.done.set()
                    continue
                if not f.started:
                    f.t_start = time.perf_counter()
                f.started = True
            try:
                p0, n = f.pcs[k]
                gi = self._gi(f.key)
                # Stripe within the expert: its pieces are spread over the
                # files by weight (RAID-0 like), so one miss reads from all
                # drives at once and the slower drive never straggles.
                fd = self.fds[self.pattern[(k + gi) % len(self.pattern)]]
                off = gi * self.block + p0
                if _FAKE_GBPS > 0:
                    # what-if: no disk read and no host copy (as with NVMe->VRAM P2P);
                    # the piece takes as long as it would at this total bandwidth.
                    # The slot gets stale data: speed tests only.
                    time.sleep(n * self.n_threads / (_FAKE_GBPS * 1e9))
                elif self.p2p is not None:
                    # the drive DMAs straight into this staging slot in VRAM
                    self.p2p.read(fd, off, (n + 4095) & ~4095, f.buf * self.p2p_stride + p0)
                elif cread is not None:
                    rc = cread(fd, off, n, bounce, self.staging.bufs[f.buf].data_ptr() + p0)
                    if rc != 0:
                        raise OSError(-rc, f"read failed at expert {f.key}")
                else:
                    want = (n + 4095) & ~4095
                    got = 0
                    while got < want:
                        r = os.preadv(fd, [mv[got:want]], off + got)
                        if r <= 0:
                            raise OSError(f"short read at expert {f.key}")
                        got += r
                    with torch.inference_mode():  # the buffers were made in inference mode
                        self.staging.bufs[f.buf][p0: p0 + n].copy_(t[:n])
            except Exception as ex:  # noqa: BLE001
                f.err = ex
            with self.qlock:
                f.left -= 1
                last = f.left == 0
            if last:
                f.t_done = time.perf_counter()
                f.done.set()
                with self.done_cv:
                    self.done_cv.notify_all()

    # ------------------------------------------------------------ device side
    def _alloc_slot(self, protect: set) -> int:
        if self.free_slots:
            return self.free_slots.pop()
        for key in self.lru:
            if key not in protect:
                slot = self.lru.pop(key)
                if key in self.pf_keys:
                    self.pf_keys.discard(key)
                    self.stats["pf_wasted"] += 1
                self.slot_cpu[key[0], key[1]] = -1
                self._dirty.add(key[0])
                return slot
        raise RuntimeError("DeepSeek V4.1 stream: expert pool too small for one layer")

    def _install(self, f, protect: set) -> None:
        """Copy a finished read into a slot (copy stream)."""
        f.done.wait()
        if f.installed:
            return
        f.installed = True
        if self.inflight.get(f.key) is f:
            del self.inflight[f.key]
        if f.err is not None:
            raise f.err
        if f.cancel:
            self.staging.release(f.buf)
            return
        t_seen = time.perf_counter()
        slot = self._alloc_slot(protect)
        src = self.staging.bufs[f.buf][: self.raw]
        with torch.xpu.stream(self.copy_stream):
            self.pool[slot].copy_(src, non_blocking=self.staging.pinned)
            if self._owner is not None:
                self._owner[slot].fill_(f.key[0] * self.E + f.key[1])
            ev = torch.xpu.Event()
            ev.record(self.copy_stream)
        if self.staging.pinned:
            self.staging.release_after(f.buf, ev)
        else:
            self.staging.release(f.buf)
        self.lru[f.key] = slot
        if f.prio > 0:
            self.pf_keys.add(f.key)
        self.slot_cpu[f.key[0], f.key[1]] = slot
        self._dirty.add(f.key[0])
        self.stats["read_bytes"] += self.block
        if f.prio == 0 and f.t_done and self.in_decode:
            s = self.stats
            s["f_n"] = s.get("f_n", 0) + 1
            s["f_queue"] = s.get("f_queue", 0.0) + (f.t_start - f.t0)
            s["f_read"] = s.get("f_read", 0.0) + (f.t_done - f.t_start)
            s["f_seen"] = s.get("f_seen", 0.0) + (t_seen - f.t_done)
            s["f_inst"] = s.get("f_inst", 0.0) + (time.perf_counter() - t_seen)

    def ensure(self, layer: int, experts: list[int]) -> torch.Tensor:
        """Make `experts` of `layer` resident; returns the layer's device slot
        row (valid on the current stream once this returns)."""
        for _ in self.ensure_iter(layer, experts):
            pass
        return self.slot_dev[layer]

    def ensure_iter(self, layer: int, experts: list[int], bypass: bool = False,
                    batched: bool = False):
        """As ensure(), but yields each expert id as soon as it is resident:
        hits at once (after the misses' reads are queued), misses in landing
        order. Before using a yielded miss, the consumer's stream must wait on
        copy_stream (wait_copies). With bypass=True (prefill; see self.bypass) a
        miss may instead be yielded from its staging buffer: the consumer finds it
        with src() and must queue its kernels before resuming the iterator.
        batched=True yields lists instead: all the hits, then each set of misses that
        landed together (bypass buffers stay valid until the iterator resumes)."""
        t0 = time.time()
        keys = [(layer, e) for e in experts]
        protect = set(keys)
        need, hits = [], []
        given: set = set()  # expert ids already yielded
        for k in keys:
            if k in self.lru:
                self.lru.move_to_end(k)
                self.stats["hits"] += 1
                hits.append(k[1])
                given.add(k[1])
                if k in self.pf_keys:
                    self.pf_keys.discard(k)
                    self.stats["pf_hit"] += 1
            else:
                need.append(k)
        if (need and len(need) <= self.sync_max and len(self.fds) == 1
                and not any(k in self.inflight for k in need)):
            for k in need:
                self._read_sync(k, protect)
                hits.append(k[1])
                given.add(k[1])
            need = []
            torch.xpu.current_stream(self.device).wait_stream(self.copy_stream)
        byp = bypass and self.bypass and len(need) >= self.bypass_min
        if need:
            # At most `cap` fetches in flight (each holds a staging buffer):
            # long prefill steps miss up to ~128 experts per layer.
            cap = max(1, len(self.staging.bufs) - 4)
            todo = list(need)
            pending: list = []
            while todo or pending:
                while todo and len(pending) < cap:
                    if not self.staging.free and not self.staging.pending:
                        # every buffer is held by a read in flight (prefetches)
                        if pending:
                            break
                        self._make_room(protect)
                    k = todo.pop(0)
                    f = self.inflight.get(k)
                    if f is not None:
                        self.stats["pf_used"] += 1
                        promote = False
                        with self.qlock:  # not started yet: re-queue at demand priority
                            if f.prio > 0 and self._cancel_unstarted(f):
                                promote = True
                        if promote:
                            self._zombies.append(f)
                            f = self._submit(k, 0)
                    else:
                        self.stats["misses"] += 1
                        f = self._submit(k, 0)
                        f.byp = byp
                    pending.append(f)
                if hits:  # reads are queued: hand out the resident ones meanwhile
                    t1 = time.time()
                    if batched:
                        yield list(hits)
                    else:
                        yield from hits
                    hits = []
                    t0 += time.time() - t1
                # Install in completion order.
                # One snapshot: a read finishing between two checks must not be
                # both installed now and kept pending (it would be yielded twice).
                done_now, rest = [], []
                for f in pending:
                    (done_now if f.done.is_set() else rest).append(f)
                landed = []
                for f in done_now:
                    if f.byp:
                        self._land_bypass(f)
                        if f.key[1] not in given:
                            given.add(f.key[1])
                            landed.append(f.key[1])
                        continue
                    self._install(f, protect)
                    if f.key in self.lru and f.key[1] not in given:
                        given.add(f.key[1])
                        landed.append(f.key[1])
                if landed:
                    t1 = time.time()
                    if batched:
                        yield landed
                        for e in landed:  # the consumer has queued its kernels
                            self._release_bypass((layer, e))
                    else:
                        for e in landed:
                            yield e
                            # the consumer has queued its kernels: a bypassed buffer can go
                            self._release_bypass((layer, e))
                    t0 += time.time() - t1
                elif len(rest) == len(pending):
                    self._flush_prefetched(protect)
                    with self.done_cv:
                        if not any(f.done.is_set() for f in rest):
                            self.done_cv.wait(0.05)
                pending = rest
            torch.xpu.current_stream(self.device).wait_stream(self.copy_stream)
        if batched:
            if hits:
                yield list(hits)
        else:
            yield from hits
        for key in [k for k in self._byp if k[0] == layer]:  # not resumed after a yield
            self._release_bypass(key)
        self._flush_prefetched(protect)
        if layer in self._dirty:
            self._row_to_dev(self.slot_dev[layer], self.slot_cpu[layer])
            self._dirty.discard(layer)
        self.stats["wait_s"] += time.time() - t0
        self._maybe_log()

    def _read_sync(self, key, protect: set) -> None:
        """Read one expert on this thread (one preadv into an aligned buffer,
        then pinned staging, then an async copy into its slot)."""
        t0 = time.perf_counter()
        l, e = key
        off = self._gi(key) * self.block
        mv = memoryview(self._sync_mm)
        want = (self.block + 4095) & ~4095
        got = 0
        while got < want:
            r = os.preadv(self.fds[0], [mv[got:want]], off + got)
            if r <= 0:
                raise OSError(f"short read at expert {key}")
            got += r
        t1 = time.perf_counter()
        slot = self._alloc_slot(protect)
        if self.sync_copy == "pageable":
            with torch.xpu.stream(self.copy_stream):
                self.pool[slot].copy_(self._sync_t[: self.raw])
            self.copy_stream.synchronize()  # the read buffer is reused next call
        else:
            buf = self.staging.get()
            src = self.staging.bufs[buf][: self.raw]
            if self._sync_pool is not None:
                # torch runs with 1 thread in the workers: split the host copy
                # over 4 threads (ctypes.memmove releases the GIL)
                d0 = src.data_ptr()
                list(self._sync_pool.map(
                    lambda j: ctypes.memmove(d0 + j[0], self._sync_addr + j[0], j[1]),
                    self._sync_jobs))
            else:
                src.copy_(self._sync_t[: self.raw])
            with torch.xpu.stream(self.copy_stream):
                self.pool[slot].copy_(src, non_blocking=self.staging.pinned)
                ev = torch.xpu.Event()
                ev.record(self.copy_stream)
            if self.staging.pinned:
                self.staging.release_after(buf, ev)
            else:
                self.staging.release(buf)
        if self.sync_verify:
            # test mode: the slot must hold exactly the bytes read from the drive
            self.copy_stream.synchronize()
            ok = torch.equal(self.pool[slot].cpu(), self._sync_t[: self.raw])
            self.stats["v_n"] = self.stats.get("v_n", 0) + 1
            self.stats["v_bad"] = self.stats.get("v_bad", 0) + (not ok)
            if not ok or self.stats["v_n"] % 500 == 0:
                logger.info("sync read verify: %d checked, %d wrong (last %s %s)",
                            self.stats["v_n"], self.stats["v_bad"], key, "ok" if ok else "WRONG")
        self.lru[key] = slot
        self.slot_cpu[l, e] = slot
        self._dirty.add(l)
        s = self.stats
        s["misses"] += 1
        s["read_bytes"] += self.block
        if self.in_decode:
            s["s_n"] = s.get("s_n", 0) + 1
            s["s_read"] = s.get("s_read", 0.0) + (t1 - t0)
            s["s_rest"] = s.get("s_rest", 0.0) + (time.perf_counter() - t1)

    def _row_to_dev(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        """Slot-table row to the device. A plain copy from pageable memory makes
        the host wait for the stream to drain; with VLLM_DS41_ASYNC_ROWS=1 (default) the row
        goes through a ring of pinned buffers instead (stream-ordered, no host
        wait). A ring entry is reused 64 rows later, long after its copy ran:
        every MoE call waits for its routing, which follows earlier copies."""
        if self._rows is None:
            dst.copy_(src)
            return
        b = self._rows[self._row_i % len(self._rows)]
        self._row_i += 1
        b.copy_(src)
        dst.copy_(b, non_blocking=True)

    def wait_copies(self) -> None:
        """Order the current stream after every slot copy issued so far."""
        torch.xpu.current_stream(self.device).wait_stream(self.copy_stream)

    def sync_table(self) -> None:
        """Bring every dirty device slot row up to date (stream-ordered), so
        kernels launched before the host sees the routing read valid slots."""
        if self._dirty:
            if len(self._dirty) > 4:
                self.slot_dev.copy_(self.slot_cpu)
            else:
                for layer in self._dirty:
                    self._row_to_dev(self.slot_dev[layer], self.slot_cpu[layer])
            self._dirty.clear()

    def idx_host(self, n: int, dtype, name: str = "_ih") -> torch.Tensor:
        """Pinned host buffer for a layer's routing ids (reused; callers wait
        on the copy before the next use). `name` keeps separate buffers."""
        b = getattr(self, name, None)
        if b is None or b.numel() < n or b.dtype != dtype:
            try:
                b = torch.empty(max(n, 256), dtype=dtype, pin_memory=True)
            except RuntimeError:
                b = torch.empty(max(n, 256), dtype=dtype)
            setattr(self, name, b)
        return b[:n]

    def fix_row(self, layer: int, experts: list[int]) -> torch.Tensor:
        """Device slot row holding only `experts` (others -1): a top-up pass
        for the pairs whose experts were missing at launch."""
        r = torch.full((self.E,), -1, dtype=torch.int32)
        for e in experts:
            r[e] = int(self.slot_cpu[layer, e])
        if self._rows is None:
            return r.to(self.device)
        d = torch.empty(self.E, dtype=torch.int32, device=self.device)
        self._row_to_dev(d, r)
        return d

    def _make_room(self, protect: set) -> None:
        """Free a staging buffer for a demand read: install landed prefetches,
        cancel queued ones, wait for a started one to finish."""
        while not self.staging.free and not self.staging.pending:
            self._flush_prefetched(protect)
            if self.staging.free or self.staging.pending:
                return
            with self.qlock:
                for f in self._queued():
                    if f.prio > 0 and self._cancel_unstarted(f):
                        self.stats["pf_dropped"] += 1
                        if self.inflight.get(f.key) is f:
                            del self.inflight[f.key]
                        self._zombies.append(f)
            with self.done_cv:
                self.done_cv.wait(0.01)

    def _flush_prefetched(self, protect: set) -> None:
        """Install prefetches that have landed (no waiting); free the buffers
        of cancelled fetches whose pieces have all been dropped."""
        if self._zombies:
            for f in [z for z in self._zombies if z.done.is_set()]:
                self._zombies.remove(f)
                self.staging.release(f.buf)
        for k, f in list(self.inflight.items()):
            if f.prio > 0 and f.done.is_set():
                self._install(f, protect)

    # ------------------------------------------------------------- step mode
    # Decode MoE layers launch their kernels on the device slot table and a recorder kernel
    # (step_miss.py) that writes which local experts were missing (largest routing-weight
    # share of a pair that wanted them) and which were used; the result goes to pinned
    # memory with an event. Nothing waits for the GPU. At the start of every step-mode layer
    # (step_layer) the host processes the records whose event completed (LRU touch, reads
    # for misses: priority 0 if heavy, 1 if light), installs landed reads into free slots
    # and keeps a reserve of free slots by evicting LRU keys into quarantine.
    # Safety without host waits:
    # - eviction: the key's table entry is set to -1 on the compute stream, then an event is
    #   recorded; kernels queued before it still read the intact slot, later ones skip it;
    #   the slot is reused only after the event completed.
    # - install: data copied on copy_stream into a free slot, the compute stream waits on
    #   copy_stream, then the new table entry is written (stream-ordered).
    # - table rows go through pinned buffers reused only after their copy's event.
    def _row_push(self, layer: int) -> None:
        for ent in self._rows2:
            if ent[1] is None or ent[1].query():
                break
        else:
            ent = [torch.empty(self.E, dtype=torch.int32, pin_memory=True), None]
            self._rows2.append(ent)
        ent[0].copy_(self.slot_cpu[layer])
        self.slot_dev[layer].copy_(ent[0], non_blocking=True)
        ev = torch.xpu.Event()
        ev.record()
        ent[1] = ev

    def _rec_entry(self):
        """A record group: G layers' records in one device buffer, cleared once, copied to
        pinned memory with one event when the group closes (VLLM_DS41_STEP_GROUP, default 8)."""
        for ent in self._recs:
            if not ent["busy"]:
                return ent
        if len(self._recs) >= 64:  # host far ahead: wait for the oldest group (rare)
            self._process_record(self._pending.popleft(), wait=True)
            return self._rec_entry()
        G, n = self.step_group, 2 * self.E
        ent = {"dev": torch.zeros(G, n, dtype=torch.float32, device=self.device),
               "host": torch.zeros(G, n, dtype=torch.float32, pin_memory=True),
               "ev": None, "busy": False, "rows": []}
        self._recs.append(ent)
        return ent

    def _close_group(self) -> None:
        ent = self._cur
        self._cur = None
        if ent is None:
            return
        g = len(ent["rows"])
        ent["host"][:g].copy_(ent["dev"][:g], non_blocking=True)
        ev = torch.xpu.Event()
        ev.record()
        ent["ev"] = ev
        self._pending.append(ent)

    def step_record(self, layer: int, idx, w, lo: int, nl: int) -> None:
        from .step_miss import record_misses

        ent = self._cur
        if ent is not None and ent["rows"] and layer <= ent["rows"][-1][0]:
            self._close_group()  # a new step started before the group filled
            ent = None
        if ent is None:
            ent = self._cur = self._rec_entry()
            ent["busy"] = True
            ent["rows"] = []
            ent["dev"].zero_()
        r = len(ent["rows"])
        d = ent["dev"][r, : 2 * nl]
        record_misses(idx, w, self.slot_dev[layer], lo, nl, d, self._owner, layer * self.E,
                      self._bad)
        ent["rows"].append((layer, lo, nl))
        if len(ent["rows"]) >= self.step_group or layer == self.L - 1:
            self._close_group()

    def _process_record(self, ent, wait: bool = False) -> None:
        if wait:
            ent["ev"].synchronize()
        st = self.stats
        h = ent["host"].numpy()  # pinned host copy, complete (event done): no torch ops per row
        for r, (layer, lo, nl) in enumerate(ent["rows"]):
            used = (h[r, nl: 2 * nl] > 0).nonzero()[0]  # ~6 per token, not all nl
            if used.size == 0:
                continue
            shares = h[r, used].tolist()
            for i, share in zip(used.tolist(), shares):
                key = (layer, lo + i)
                if key in self.lru:
                    self.lru.move_to_end(key)
                    st["hits"] += 1
                    continue
                st["skipped"] = st.get("skipped", 0) + 1
                st["misses"] += 1
                if self.step_noinstall or key in self.inflight or key in self._landing_keys:
                    continue
                heavy = share >= self.step_heavy
                st["skip_heavy"] = st.get("skip_heavy", 0) + heavy
                self._bg_submit(key, 0 if heavy else 1)
        ent["busy"] = False

    def _bg_submit(self, key, prio: int) -> None:
        if len(self.staging.free) <= 4:
            self._retry.append((key, prio))
            self.stats["step_retry"] = self.stats.get("step_retry", 0) + 1
            return
        self._submit(key, prio, bg=True)
        self.stats["bg_issued"] = self.stats.get("bg_issued", 0) + 1

    # ---- VLLM_DS41_STEP_HEAVY=f: step mode, but a miss that carries >= f of some token's
    # routing weight is read now and added by a top-up pass instead of skipped. Full skip
    # broke ~1 in 3 thinking-mode tool calls (2026-12-06): the error builds up in the KV the
    # model writes while generating. Light misses stay skipped (read in the background).
    # Cost: one host wait per MoE layer (heavy_wait), on an event queued before the layer's
    # expert kernels, so the host reads the shares while they run.
    def heavy_check(self, layer: int, idx, w, lo: int, nl: int):
        """Device: miss shares of this layer's local experts into a small buffer, copied to
        pinned memory, then an event. Queue it before the layer's expert kernels."""
        from .step_miss import record_misses

        if getattr(self, "_hv_dev", None) is None or self._hv_dev.numel() < 2 * nl:
            self._hv_dev = torch.zeros(2 * nl, dtype=torch.float32, device=self.device)
            self._hv_host = torch.zeros(2 * nl, dtype=torch.float32, pin_memory=True)
        d = self._hv_dev[: 2 * nl]
        d.zero_()
        record_misses(idx, w, self.slot_dev[layer], lo, nl, d)
        self._hv_host[:nl].copy_(d[:nl], non_blocking=True)
        ev = torch.xpu.Event()
        ev.record()
        return ev, nl

    def heavy_wait(self, layer: int, hv, thr: float, lo: int) -> list[int]:
        """Host: wait for heavy_check's copy; read the misses with share >= thr now.
        Returns the experts now resident that the layer's kernels skipped (top-up)."""
        ev, nl = hv
        t0 = time.perf_counter()
        ev.synchronize()
        t1 = time.perf_counter()
        st = self.stats
        st["hv_n"] = st.get("hv_n", 0) + 1
        st["hv_sync"] = st.get("hv_sync", 0.0) + (t1 - t0)
        h = self._hv_host[:nl].numpy()
        heavy = (h >= thr).nonzero()[0]
        if heavy.size == 0:
            return []
        got = self._heavy_fetch(layer, [lo + int(i) for i in heavy.tolist()])
        st["hv_layers"] = st.get("hv_layers", 0) + 1
        st["hv_want"] = st.get("hv_want", 0) + int(heavy.size)
        st["hv_got"] = st.get("hv_got", 0) + len(got)
        st["hv_fetch"] = st.get("hv_fetch", 0.0) + (time.perf_counter() - t1)
        return got

    def _heavy_fetch(self, layer: int, experts: list[int]) -> list[int]:
        """Make `experts` of `layer` resident now (demand reads ahead of background ones).

        Runs right after an event sync that follows every kernel queued before this layer's
        expert kernels. So quarantined slots are free, and a slot of another layer may be
        taken (its row is pushed by step_layer before that layer runs again). A slot of this
        layer is never taken: its queued kernels may still read it."""
        st = self.stats
        while self._quar:  # their events precede the one just synchronized
            self.free_slots.append(self._quar.popleft()[0])
        with self.staging.cv:
            self.staging._reclaim(block=False)
        got, fetches = [], []
        for e in experts:
            key = (layer, e)
            if key in self.lru:
                got.append(e)
                continue
            if key in self._landing_keys:  # copied into a slot, not published yet
                ent = next(x for x in self._landing if x[0] == key)
                self._landing.remove(ent)
                self._landing_keys.discard(key)
                ent[2].synchronize()
                self.lru[key] = ent[1]
                self.slot_cpu[layer, e] = ent[1]
                self._dirty.add(layer)
                got.append(e)
                continue
            f = self.inflight.get(key)
            if f is not None and not f.started:
                with self.qlock:  # a queued background read: re-queue it at demand priority
                    if self._cancel_unstarted(f):
                        if self.inflight.get(key) is f:
                            del self.inflight[key]
                        self._zombies.append(f)
                        f = None
            if f is None:
                if not self.staging.free:
                    st["hv_nobuf"] = st.get("hv_nobuf", 0) + 1
                    continue
                f = self._submit(key, -1)
            fetches.append(f)
        for f in fetches:
            f.done.wait()
        copied = []
        for f in fetches:
            if self.inflight.get(f.key) is f:
                del self.inflight[f.key]
            f.installed = True
            if f.err is not None:
                raise f.err
            if f.cancel:
                self.staging.release(f.buf)
                continue
            slot = self._heavy_slot(layer)
            if slot < 0:
                self.staging.release(f.buf)
                st["hv_noslot"] = st.get("hv_noslot", 0) + 1
                continue
            with torch.xpu.stream(self.copy_stream):
                self.pool[slot].copy_(self.staging.bufs[f.buf][: self.raw],
                                      non_blocking=self.staging.pinned)
                if self._owner is not None:
                    self._owner[slot].fill_(f.key[0] * self.E + f.key[1])
            copied.append((f, slot))
        if copied:
            ev = torch.xpu.Event()
            ev.record(self.copy_stream)
            for f, slot in copied:
                if self.staging.pinned:
                    self.staging.release_after(f.buf, ev)
                else:
                    self.staging.release(f.buf)
                self.lru[f.key] = slot
                self.slot_cpu[f.key[0], f.key[1]] = slot
                got.append(f.key[1])
            self._dirty.add(layer)  # pushed by the next step_layer; the top-up uses fix_row
            st["read_bytes"] += self.block * len(copied)
            torch.xpu.current_stream(self.device).wait_stream(self.copy_stream)
        return got

    def _heavy_slot(self, layer: int) -> int:
        if self.free_slots:
            return self.free_slots.pop()
        for key in self.lru:  # least recently used first, any layer but this one
            if key[0] != layer:
                slot = self.lru.pop(key)
                self.pf_keys.discard(key)
                self.slot_cpu[key[0], key[1]] = -1
                self._dirty.add(key[0])
                self.stats["step_evict"] = self.stats.get("step_evict", 0) + 1
                return slot
        return -1

    def _evict_to_quarantine(self) -> bool:
        for key in self.lru:
            slot = self.lru.pop(key)
            self.pf_keys.discard(key)
            self.slot_cpu[key[0], key[1]] = -1
            self._row_push(key[0])
            ev = torch.xpu.Event()
            ev.record()
            self._quar.append((slot, ev))
            self.stats["step_evict"] = self.stats.get("step_evict", 0) + 1
            return True
        return False

    # ---- VLLM_DS41_STEP_GRAPH: the per-layer part runs inside the decode graph ----
    def graph_prepare(self) -> None:
        """Buffers the in-graph recorder writes to (made before graph capture)."""
        if getattr(self, "_grec_dev", None) is not None:
            return
        self._grec_dev = torch.zeros(self.L, 2 * self.E, dtype=torch.float32, device=self.device)
        self._grec_host = torch.zeros(self.L, 2 * self.E, dtype=torch.float32, pin_memory=True)
        self._grec_rows: dict = {}
        self._grec_ev = None
        self._grec_steps = 0

    def graph_record(self, layer: int, idx, w, lo: int, nl: int) -> None:
        """Device only (captured): this layer's miss records into its row."""
        from .step_miss import record_misses

        d = self._grec_dev[layer, : 2 * nl]
        d.zero_()
        record_misses(idx, w, self.slot_dev[layer], lo, nl, d, self._owner, layer * self.E,
                      self._bad)
        self._grec_rows[layer] = (lo, nl)

    def graph_step(self) -> None:
        """Once per step on the host (from the Engram lookup): take the records of the
        previous copy if it landed, start the next copy, then the usual housekeeping
        (installs, quarantine, retries). Never waits for the GPU."""
        if getattr(self, "_grec_dev", None) is None:
            return
        ev = self._grec_ev
        if ev is not None and ev.query():
            self._grec_ev = ev = None
            h = self._grec_host
            st = self.stats
            for layer, (lo, nl) in self._grec_rows.items():
                used = torch.nonzero(h[layer, nl: 2 * nl] > 0).flatten()
                if used.numel() == 0:
                    continue
                shares = h[layer, : nl][used].tolist()
                for i, share in zip(used.tolist(), shares):
                    key = (layer, lo + i)
                    if key in self.lru:
                        self.lru.move_to_end(key)
                        st["hits"] += 1
                        continue
                    st["skipped"] = st.get("skipped", 0) + 1
                    st["misses"] += 1
                    if self.step_noinstall or key in self.inflight or key in self._landing_keys:
                        continue
                    heavy = share >= self.step_heavy
                    st["skip_heavy"] = st.get("skip_heavy", 0) + heavy
                    self._bg_submit(key, 0 if heavy else 1)
        if ev is None and self._grec_rows:
            self._grec_host.copy_(self._grec_dev, non_blocking=True)
            self._grec_ev = torch.xpu.Event()
            self._grec_ev.record()
        self._grec_steps += 1
        self.step_layer()

    def _push_layers(self, layers) -> None:
        """Slot-table rows of `layers` to the device (stream-ordered): row by row for one or
        two rows, else the whole table in one copy (61 KB: one copy and one event instead of
        a copy and an event per row)."""
        if len(layers) <= 2:
            for layer in layers:
                self._row_push(layer)
            return
        for ent in self._tabs:
            if ent[1] is None or ent[1].query():
                break
        else:
            ent = [torch.empty(self.L, self.E, dtype=torch.int32, pin_memory=True), None]
            self._tabs.append(ent)
        ent[0].copy_(self.slot_cpu)
        self.slot_dev.copy_(ent[0], non_blocking=True)
        ev = torch.xpu.Event()
        ev.record()
        ent[1] = ev
        self.stats["tab_push"] = self.stats.get("tab_push", 0) + 1

    def step_layer(self) -> None:
        """Host work at the start of a step-mode MoE layer; never waits for the GPU.

        Runs at every VLLM_DS41_STEP_EVERY-th call (default 4), and at any call that finds
        rows the exact (prefill) path changed, which must reach the device before the next
        decode kernels. Installs land up to N-1 layers later than with N = 1."""
        self._st_calls += 1
        if self._st_calls % self.step_every and not self._dirty:
            return
        if not (self.batch_push and self.step_twophase):
            self._step_layer_rowwise()
            return
        if self._st_calls % 8 == 0 or len(self.staging.free) <= 8:
            with self.staging.cv:
                self.staging._reclaim(block=False)
        while self._quar and self._quar[0][1].query():
            self.free_slots.append(self._quar.popleft()[0])
        push = set(self._dirty)  # rows the exact (prefill) path changed
        self._dirty.clear()
        while self._landing and self._landing[0][2].query():
            key, slot, _ = self._landing.popleft()  # data complete: publish without a wait
            self._landing_keys.discard(key)
            if key in self.lru:  # the exact (prefill) path read it meanwhile: slot unused
                self.free_slots.append(slot)
                continue
            self.lru[key] = slot
            self.slot_cpu[key[0], key[1]] = slot
            push.add(key[0])
        while self._pending and self._pending[0]["ev"].query():
            self._process_record(self._pending.popleft())
        n = len(self._retry)
        while n and len(self.staging.free) > 4:
            key, prio = self._retry.popleft()
            n -= 1
            if key not in self.lru and key not in self.inflight and key not in self._landing_keys:
                self._submit(key, prio, bg=True)
                self.stats["bg_issued"] = self.stats.get("bg_issued", 0) + 1
        if self._zombies:
            for z in [z for z in self._zombies if z.done.is_set()]:
                self._zombies.remove(z)
                self.staging.release(z.buf)
        landed = [f for f in self.inflight.values() if f.bg and f.done.is_set()]
        copied = []
        for f in landed:
            if not self.free_slots:
                break
            del self.inflight[f.key]
            f.installed = True
            if f.err is not None:
                raise f.err
            if f.cancel:
                self.staging.release(f.buf)
                continue
            slot = self.free_slots.pop()
            with torch.xpu.stream(self.copy_stream):
                self.pool[slot].copy_(self.staging.bufs[f.buf][: self.raw],
                                      non_blocking=self.staging.pinned)
                if self._owner is not None:
                    self._owner[slot].fill_(f.key[0] * self.E + f.key[1])
            copied.append((f, slot))
        if copied:
            ev = torch.xpu.Event()  # one event after this run's copies
            ev.record(self.copy_stream)
            for f, slot in copied:
                if self.staging.pinned:
                    self.staging.release_after(f.buf, ev)
                else:
                    self.staging.release(f.buf)
                self._landing.append((f.key, slot, ev))
                self._landing_keys.add(f.key)
            self.stats["read_bytes"] += self.block * len(copied)
            self.stats["step_install"] = self.stats.get("step_install", 0) + len(copied)
        evicted = []
        while len(self.free_slots) + len(self._quar) + len(evicted) < self.step_reserve and self.lru:
            key = next(iter(self.lru))
            evicted.append(self.lru.pop(key))
            self.pf_keys.discard(key)
            self.slot_cpu[key[0], key[1]] = -1
            push.add(key[0])
        if push:
            self._push_layers(push)
        if evicted:
            # one event after the table push: kernels queued before it may still read the
            # evicted slots; later ones see -1. The slots are reused once it completed.
            ev = torch.xpu.Event()
            ev.record()
            for slot in evicted:
                self._quar.append((slot, ev))
            self.stats["step_evict"] = self.stats.get("step_evict", 0) + len(evicted)
        self._maybe_log()

    def _step_layer_rowwise(self) -> None:
        """step_layer as before VLLM_DS41_STEP_BATCH_PUSH (a push and an event per change)."""
        if self._st_calls % 8 == 0 or len(self.staging.free) <= 8:
            with self.staging.cv:
                self.staging._reclaim(block=False)
        while self._quar and self._quar[0][1].query():
            self.free_slots.append(self._quar.popleft()[0])
        done_layers = set()
        while self._landing and self._landing[0][2].query():
            key, slot, _ = self._landing.popleft()  # data complete: publish without a wait
            self._landing_keys.discard(key)
            if key in self.lru:  # the exact (prefill) path read it meanwhile: slot unused
                self.free_slots.append(slot)
                continue
            self.lru[key] = slot
            self.slot_cpu[key[0], key[1]] = slot
            done_layers.add(key[0])
        for layer in done_layers:
            self._row_push(layer)
        while self._pending and self._pending[0]["ev"].query():
            self._process_record(self._pending.popleft())
        n = len(self._retry)
        while n and len(self.staging.free) > 4:
            key, prio = self._retry.popleft()
            n -= 1
            if key not in self.lru and key not in self.inflight and key not in self._landing_keys:
                self._submit(key, prio, bg=True)
                self.stats["bg_issued"] = self.stats.get("bg_issued", 0) + 1
        if self._zombies:
            for z in [z for z in self._zombies if z.done.is_set()]:
                self._zombies.remove(z)
                self.staging.release(z.buf)
        for layer in list(self._dirty):  # rows changed by the exact (prefill) path
            self._row_push(layer)
        self._dirty.clear()
        landed = [f for f in self.inflight.values() if f.bg and f.done.is_set()]
        new_layers = set()
        for f in landed:
            if not self.free_slots:
                break
            del self.inflight[f.key]
            f.installed = True
            if f.err is not None:
                raise f.err
            if f.cancel:
                self.staging.release(f.buf)
                continue
            slot = self.free_slots.pop()
            with torch.xpu.stream(self.copy_stream):
                self.pool[slot].copy_(self.staging.bufs[f.buf][: self.raw],
                                      non_blocking=self.staging.pinned)
                if self._owner is not None:
                    self._owner[slot].fill_(f.key[0] * self.E + f.key[1])
                ev = torch.xpu.Event()
                ev.record(self.copy_stream)
            if self.staging.pinned:
                self.staging.release_after(f.buf, ev)
            else:
                self.staging.release(f.buf)
            self.stats["read_bytes"] += self.block
            self.stats["step_install"] = self.stats.get("step_install", 0) + 1
            if self.step_twophase:
                self._landing.append((f.key, slot, ev))
                self._landing_keys.add(f.key)
                continue
            self.lru[f.key] = slot
            self.slot_cpu[f.key[0], f.key[1]] = slot
            new_layers.add(f.key[0])
        if new_layers:
            torch.xpu.current_stream(self.device).wait_stream(self.copy_stream)
            for layer in new_layers:
                self._row_push(layer)
        while len(self.free_slots) + len(self._quar) < self.step_reserve:
            if not self._evict_to_quarantine():
                break
        self._maybe_log()

    def fetch_background(self, keys: list[tuple[int, int]]) -> None:
        """Queue reads without waiting (VLLM_DS41_SKIP_MISS): low priority, never
        cancelled by prefetch(); installed by _flush_prefetched when landed, or
        promoted if a demand read needs them first."""
        # Buffers whose H2D copy finished sit in staging.pending until reclaimed; only get()
        # reclaims, and skip mode issues no demand reads, so reclaim here (non-blocking).
        with self.staging.cv:
            self.staging._reclaim(block=False)
        for k in keys:
            self.stats["skipped"] = self.stats.get("skipped", 0) + 1
            if k in self.lru or k in self.inflight or len(self.staging.free) <= 8:
                continue
            self._submit(k, 1)
            self.stats["bg_issued"] = self.stats.get("bg_issued", 0) + 1

    def prefetch(self, keys: list[tuple[int, int]], prio: int = 1) -> None:
        """Queue low-priority reads (only into free staging buffers, keeping a
        margin for demand reads); drops older prefetches not yet started."""
        self.pf_round += 1
        want = set(keys)
        with self.qlock:
            old = {id(f): f for f in self._queued() if f.prio > 0 and f.key not in want}
            for f in old.values():
                if self._cancel_unstarted(f):
                    self.stats["pf_dropped"] += 1
        for f in old.values():
            if f.cancel and self.inflight.get(f.key) is f:
                del self.inflight[f.key]
                self._zombies.append(f)
        for k in keys:
            if len(self.staging.free) <= 8:
                break
            if k in self.lru or k in self.inflight:
                continue
            self._submit(k, prio)
            self.stats["pf_issued"] += 1

    _tm = None

    def note_timing(self, T: int, sync_s, ensure_s, launch_s, gpu_s, layer: int = -1,
                    nmiss: int = 0) -> None:
        """Per-call host times of the streamed MoE (decode steps only), split
        by whether the call had to read experts, plus misses per layer."""
        if T > 4:
            return
        if self._tm is None:
            self._tm = [0, 0.0, 0.0, 0.0, 0.0, time.time(), 0, 0.0, 0]
            self._tm_layer = [0] * self.L
        tm = self._tm
        tm[0] += 1; tm[1] += sync_s; tm[2] += ensure_s; tm[3] += launch_s; tm[4] += gpu_s
        if nmiss:
            tm[6] += 1; tm[7] += ensure_s; tm[8] += nmiss
            if 0 <= layer < self.L:
                self._tm_layer[layer] += nmiss
        if tm[0] % 4000 == 0:
            n = tm[0]
            nm = max(tm[6], 1)
            nh = max(n - tm[6], 1)
            logger.info("expert stream timing: %d calls, per call ms: routing sync %.3f, "
                        "ensure %.3f, kernel launch %.3f, kernel run (sync) %.3f; "
                        "%.1f calls/s", n, 1e3 * tm[1] / n, 1e3 * tm[2] / n, 1e3 * tm[3] / n,
                        1e3 * tm[4] / n, n / (time.time() - tm[5]))
            logger.info("expert stream misses: %.1f%% of calls read experts (%.2f reads each), "
                        "ensure ms: %.3f with reads, %.3f without; misses per layer: %s",
                        100 * tm[6] / n, tm[8] / nm, 1e3 * tm[7] / nm,
                        1e3 * (tm[2] - tm[7]) / nh, ",".join(map(str, self._tm_layer)))
            self._tm = None

    def src(self, layer: int, e: int):
        """(rows, index) holding expert e of `layer`: its cache slot, or for a bypassed
        prefill miss its VRAM staging buffer (valid until the consumer resumes ensure_iter)."""
        b = self._byp.get((layer, e))
        if b is not None:
            return self.staging.bufs, b
        return self.pool, self.lru[(layer, e)]

    def _land_bypass(self, f) -> None:
        """A bypassed miss has landed: keep its staging buffer for the consumer."""
        if self.inflight.get(f.key) is f:
            del self.inflight[f.key]
        f.installed = True
        if f.err is not None:
            raise f.err
        self._byp[f.key] = f.buf
        self.stats["read_bytes"] += self.block
        self.stats["bypassed"] = self.stats.get("bypassed", 0) + 1

    def _release_bypass(self, key) -> None:
        """The consumer has queued its kernels on expert `key`: free the staging buffer
        once they have run."""
        b = self._byp.pop(key, None)
        if b is not None:
            ev = torch.xpu.Event()
            ev.record(torch.xpu.current_stream(self.device))
            self.staging.release_after(b, ev)

    def parts(self, layer: int, e: int):
        from .fp4_moe import expert_parts

        pool, i = self.src(layer, e)
        return expert_parts(pool, i, self.lay)

    def _maybe_log(self) -> None:
        if time.time() - self._last_log < 30:
            return
        self._last_log = time.time()
        s = self.stats
        tot = s["hits"] + s["misses"] + s["pf_used"]
        logger.info("expert stream: %d resident, hit %.1f%% (%d hits, %d misses, %d from "
                    "prefetch; %d prefetches, %d dropped, %d landed+used, %d evicted unused), "
                    "%.1f GiB read, wait %.1f s, %d prefill misses bypassed",
                    len(self.lru), 100.0 * s["hits"] / max(tot, 1), s["hits"], s["misses"],
                    s["pf_used"], s["pf_issued"], s["pf_dropped"], s["pf_hit"], s["pf_wasted"],
                    s["read_bytes"] / 2**30, s["wait_s"], s.get("bypassed", 0))
        _malloc_trim("serving")
        if s.get("st_n"):
            n = s["st_n"]
            logger.info("expert step mode host ms per layer: housekeeping %.3f, kernel launch %.3f, "
                        "recorder %.3f (%d calls)", 1e3 * s["st_layer"] / n, 1e3 * s["st_launch"] / n,
                        1e3 * s["st_rec"] / n, n)
        if self.step_mode and s.get("bg_issued") is not None:
            bad = int(self._bad.item()) if self._bad is not None else -1
            logger.info("expert step mode: %d misses skipped (%d heavy), %d reads, %d installs, "
                        "%d evictions, %d retries, quarantine %d, free %d, pending records %d, "
                        "owner-tag mismatches %d, %d whole-table pushes", s.get("skipped", 0),
                        s.get("skip_heavy", 0), s.get("bg_issued", 0), s.get("step_install", 0),
                        s.get("step_evict", 0), s.get("step_retry", 0), len(self._quar),
                        len(self.free_slots), len(self._pending), bad, s.get("tab_push", 0))
        if s.get("hv_n"):
            n = s["hv_n"]
            nl = max(s.get("hv_layers", 0), 1)
            logger.info("expert step heavy (VLLM_DS41_STEP_HEAVY): %d layer waits, %.3f ms each; "
                        "%d layers read %d of %d heavy misses (%.3f ms per such layer), "
                        "%d without a staging buffer, %d without a slot", n, 1e3 * s["hv_sync"] / n,
                        s.get("hv_layers", 0), s.get("hv_got", 0), s.get("hv_want", 0),
                        1e3 * s.get("hv_fetch", 0.0) / nl, s.get("hv_nobuf", 0),
                        s.get("hv_noslot", 0))
        if s.get("skipped"):
            logger.info("expert skip-miss: %d experts skipped in decode, %d background reads queued, "
                        "%d heavy misses read instead (VLLM_DS41_SKIP_MAX_FRAC), %d read in short prefill steps",
                        s["skipped"], s.get("bg_issued", 0), s.get("skip_kept", 0),
                        s.get("skip_prefill_read", 0))
        if s.get("s_n"):
            n = s["s_n"]
            logger.info("expert sync read ms (decode, %d): read %.3f, staging + copy launch %.3f",
                        n, 1e3 * s["s_read"] / n, 1e3 * s["s_rest"] / n)
        if s.get("f_n"):
            n = s["f_n"]
            logger.info("expert fetch ms (demand, %d): queued %.3f, read+copy %.3f, landed->noticed "
                        "%.3f, install %.3f", n, 1e3 * s["f_queue"] / n, 1e3 * s["f_read"] / n,
                        1e3 * s["f_seen"] / n, 1e3 * s["f_inst"] / n)
