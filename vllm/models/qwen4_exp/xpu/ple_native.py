# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native PLE row reads (PLETableFiles.read with VLLM_QWEN4_EXP_PLE_NATIVE=1, the default).

A step reads one row (90 bytes in the INT4 table) per token and n-gram head; the rows are
scattered over a ~27 GB table, so a 16k-token prefill chunk is ~100k separate reads per card.
The Python reader issued them as os.preadv calls from a thread pool: the syscalls ran in
parallel, but the Python around each one (slicing, the call, the result check) holds the GIL,
so all of that ran one row at a time. Here C threads do the whole loop: each row is read
with buffered pread (page cache kept, so hot rows stay cheap) straight into its output row,
with no GIL held (ctypes releases it). Ported from the DeepSeek V4.1 Engram gather.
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

typedef struct { const int32_t *fds; const int64_t *bases; const int64_t *shard;
                 const int64_t *local; uint8_t *out; int64_t rb, n;
                 atomic_llong next; atomic_int err; } ctx_t;
#define CHUNK 16

static void *run(void *p) {
    ctx_t *c = p;
    for (;;) {
        int64_t k0 = atomic_fetch_add(&c->next, CHUNK);
        if (k0 >= c->n || atomic_load(&c->err)) break;
        int64_t k1 = k0 + CHUNK < c->n ? k0 + CHUNK : c->n;
        for (int64_t k = k0; k < k1; k++) {
            int64_t s = c->shard[k];
            uint8_t *dst = c->out + k * c->rb;
            int64_t off = c->bases[s] + c->local[k] * c->rb, got = 0;
            while (got < c->rb) {
                ssize_t r = pread(c->fds[s], dst + got, (size_t)(c->rb - got), off + got);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) { atomic_store(&c->err, r < 0 ? errno : EIO); return NULL; }
                got += r;
            }
        }
    }
    return NULL;
}

/* Row k: rb bytes at bases[shard[k]] + local[k] * rb of fds[shard[k]] -> out + k * rb.
   Returns 0 or an errno. */
int ple_gather(const int32_t *fds, const int64_t *bases, const int64_t *shard,
               const int64_t *local, int64_t n, int64_t rb, uint8_t *out,
               int nthreads, int min_rows) {
    ctx_t c;
    c.fds = fds; c.bases = bases; c.shard = shard; c.local = local; c.out = out;
    c.rb = rb; c.n = n;
    atomic_init(&c.next, 0); atomic_init(&c.err, 0);
    int64_t want = (n + min_rows - 1) / (min_rows > 0 ? min_rows : 1);
    int nt = nthreads < want ? nthreads : (int)want;
    if (nt < 1) nt = 1;
    if (nt > 256) nt = 256;
    pthread_t th[256];
    int started = 0;
    for (int i = 0; i < nt - 1; i++)
        if (pthread_create(&th[started], NULL, run, &c) == 0) started++;
    run(&c);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    return atomic_load(&c.err);
}
"""

_lib = None
_lock = threading.Lock()


def _build():
    global _lib
    with _lock:
        if _lib is None:
            d = tempfile.mkdtemp(prefix="qwen4_ple_")
            src, so = os.path.join(d, "ple.c"), os.path.join(d, "ple.so")
            with open(src, "w") as fh:
                fh.write(_SRC)
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so, src],
                           check=True, capture_output=True, timeout=120)
            lib = ctypes.CDLL(so)
            p = ctypes.c_void_p
            lib.ple_gather.argtypes = [p, p, p, p, ctypes.c_int64, ctypes.c_int64, p,
                                       ctypes.c_int, ctypes.c_int]
            lib.ple_gather.restype = ctypes.c_int
            _lib = lib
    return _lib


def available() -> bool:
    try:
        _build()
        return True
    except Exception:  # noqa: BLE001 - no compiler: the Python reader stays in use
        return False


def gather(fds: np.ndarray, bases: np.ndarray, shard: np.ndarray, local: np.ndarray,
           row_bytes: int, out: np.ndarray, threads: int, min_rows: int = 16) -> None:
    """Rows (shard[k], local[k]) -> out[k] (uint8 [n, row_bytes], C-contiguous)."""
    lib = _build()
    shard = np.ascontiguousarray(shard, dtype=np.int64)
    local = np.ascontiguousarray(local, dtype=np.int64)
    assert out.flags.c_contiguous and out.dtype == np.uint8 and out.shape[1] == row_bytes
    err = lib.ple_gather(fds.ctypes.data, bases.ctypes.data, shard.ctypes.data,
                         local.ctypes.data, len(shard), int(row_bytes), out.ctypes.data,
                         int(threads), int(min_rows))
    if err:
        raise OSError(err, f"PLE row read failed: {os.strerror(err)}")
