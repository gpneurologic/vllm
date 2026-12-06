# SPDX-License-Identifier: Apache-2.0
"""Native Engram row gather for the DeepSeek V4.1 XPU model (offload.lookup_all with
VLLM_DS41_ENGRAM_NATIVE=1).

The Engram tables (~94-110 GB) are read row by row from the checkpoint. Through the mmap each
row is a page fault, and a fault waits for its NVMe read before the next one starts: a long
prompt's lookup ran at ~19k faults/s per worker (~57k IOPS on a drive that does many times
that), about a minute of a cold 60k-token prompt, while the cards idled. Here C threads read
the rows with buffered pread (page cache kept: hot rows stay cheap; POSIX_FADV_RANDOM: no
readahead) straight into the output rows, up to `threads` reads in flight per call, without
the GIL (ctypes releases it).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import threading

import numpy as np

_SRC = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct { int64_t fd, base, rb, n, ostride; const int64_t *idx; uint8_t *out; } job_t;
typedef struct { const job_t *jobs; int nj; int64_t total; const int64_t *starts;
                 atomic_llong next; atomic_int err; } ctx_t;
#define CHUNK 8

static void *run(void *p) {
    ctx_t *c = p;
    int j = 0;
    for (;;) {
        int64_t k0 = atomic_fetch_add(&c->next, CHUNK);
        if (k0 >= c->total || atomic_load(&c->err)) break;
        int64_t k1 = k0 + CHUNK < c->total ? k0 + CHUNK : c->total;
        for (int64_t k = k0; k < k1; k++) {
            while (j > 0 && c->starts[j] > k) j--;
            while (j + 1 < c->nj && c->starts[j + 1] <= k) j++;
            const job_t *b = &c->jobs[j];
            int64_t i = k - c->starts[j];
            uint8_t *dst = b->out + i * b->ostride;
            int64_t off = b->base + b->idx[i] * b->rb, got = 0;
            while (got < b->rb) {
                ssize_t r = pread((int)b->fd, dst + got, (size_t)(b->rb - got), off + got);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) { atomic_store(&c->err, r < 0 ? errno : EIO); return NULL; }
                got += r;
            }
        }
    }
    return NULL;
}

/* Row idx[i] of each job (bytes [base + idx[i] * rb, + rb) of fd) into out + i * ostride.
   Returns 0 or an errno. min_rows: rows per thread at least (few rows: fewer threads). */
int ds41_gather(const job_t *jobs, int nj, int nthreads, int min_rows) {
    int64_t *starts = malloc(sizeof(int64_t) * (nj > 0 ? nj : 1));
    if (!starts) return ENOMEM;
    int64_t t = 0;
    for (int j = 0; j < nj; j++) { starts[j] = t; t += jobs[j].n; }
    ctx_t c;
    c.jobs = jobs; c.nj = nj; c.total = t; c.starts = starts;
    atomic_init(&c.next, 0); atomic_init(&c.err, 0);
    int64_t want = (t + min_rows - 1) / (min_rows > 0 ? min_rows : 1);
    int nt = nthreads < want ? nthreads : (int)want;
    if (nt > 256) nt = 256;
    pthread_t th[256];
    int started = 0;
    for (int i = 0; i < nt - 1; i++)
        if (pthread_create(&th[started], NULL, run, &c) == 0) started++;
    run(&c);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    free(starts);
    return atomic_load(&c.err);
}
"""


class _Job(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int64), ("base", ctypes.c_int64), ("rb", ctypes.c_int64),
                ("n", ctypes.c_int64), ("ostride", ctypes.c_int64),
                ("idx", ctypes.c_void_p), ("out", ctypes.c_void_p)]


_lib = None
_lock = threading.Lock()
_fds: dict[str, int] = {}


def _build():
    global _lib
    with _lock:
        if _lib is None:
            d = tempfile.mkdtemp(prefix="ds41_engram_")
            src, so = os.path.join(d, "eg.c"), os.path.join(d, "eg.so")
            with open(src, "w") as fh:
                fh.write(_SRC)
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so, src],
                           check=True, capture_output=True, timeout=120)
            lib = ctypes.CDLL(so)
            lib.ds41_gather.argtypes = [ctypes.POINTER(_Job), ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int]
            lib.ds41_gather.restype = ctypes.c_int
            _lib = lib
    return _lib


def _fd(path: str) -> int:
    """A buffered read-only fd of `path` without readahead (rows are scattered)."""
    fd = _fds.get(path)
    if fd is None:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        _fds[path] = fd
    return fd


def gather(jobs: list, threads: int, min_rows: int = 32) -> None:
    """jobs: [(path, base offset, row bytes, row ids, out, out row stride)]: row ids[i] of the
    tensor at `base` of file `path` -> the bytes at out[i] (out: a numpy uint8 array or view
    whose row i starts i * stride bytes after its first byte). All jobs in one call."""
    lib = _build()
    arr = (_Job * len(jobs))()
    keep = []
    for k, (path, base, rb, ids, out, stride) in enumerate(jobs):
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        keep.append(ids)
        arr[k] = _Job(_fd(path), int(base), int(rb), len(ids), int(stride), ids.ctypes.data,
                      out.ctypes.data)
    err = lib.ds41_gather(arr, len(jobs), int(threads), int(min_rows))
    if err:
        raise OSError(err, f"Engram row read failed: {os.strerror(err)}")
