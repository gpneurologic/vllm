# SPDX-License-Identifier: Apache-2.0
"""Native expert reader for the DeepSeek V4.1 streamer (VLLM_DS41_NATIVE_READER=1).

stream.py's Python reader threads take the GIL for every piece of a fetch: to pop it from
the queue, to account for it, to signal completion. While the main thread runs Python, a
finished piece waits for the GIL before its thread can start the next one, so the drives'
queues drain. Here the reader threads are C threads: they pop pieces by (priority, order)
as the Python queue does, read them (P2P ioctl into VRAM, or O_DIRECT pread + copy into
host staging) and count them down without touching Python. One Python thread waits (GIL
released) for finished fetches and sets their events. Cancel works as before: only a fetch
none of whose pieces has started can be cancelled.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile

_SRC = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct p2p_read { int32_t fd; uint32_t id; uint64_t file_off; uint64_t len; uint64_t buf_off;
                  int64_t result; };   /* p2p.py _Read */

#define CAP 4096          /* fetch slots; a handle is (generation << 12) | slot */
#define MAXP 64           /* pieces per fetch */
typedef struct { int fd; int64_t off, len, dst; } piece_t;
typedef struct { int64_t h; int n, left, started, err; double t_start, t_done;
                 piece_t pc[MAXP]; } fetch_t;
typedef struct { int prio; int64_t seq, h; int idx, k; } ent_t;
typedef struct { int64_t h; int err; double ts, td; } done_t;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv_work = PTHREAD_COND_INITIALIZER, cv_done = PTHREAD_COND_INITIALIZER;
static fetch_t F[CAP];
static int freel[CAP], nfree, inited;
static ent_t *heap; static int hn, hcap;
static done_t *dq; static int dq_n, dq_cap;
static int64_t seq, gen;
static int p2p_fd = -1; static uint32_t p2p_id; static unsigned long ioc_read;
static long bounce_bytes;

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9;
}
static int before(const ent_t *a, const ent_t *b) {
    return a->prio != b->prio ? a->prio < b->prio : a->seq < b->seq;
}
static int hpush(ent_t e) {
    if (hn == hcap) {
        int nc = hcap ? 2 * hcap : 1024;
        ent_t *nh = realloc(heap, nc * sizeof(ent_t));
        if (!nh) return -1;
        heap = nh; hcap = nc;
    }
    int i = hn++;
    while (i) { int p = (i - 1) / 2; if (!before(&e, &heap[p])) break; heap[i] = heap[p]; i = p; }
    heap[i] = e;
    return 0;
}
static ent_t hpop(void) {
    ent_t top = heap[0], last = heap[--hn];
    int i = 0;
    if (!hn) return top;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= hn) break;
        if (c + 1 < hn && before(&heap[c + 1], &heap[c])) c++;
        if (!before(&heap[c], &last)) break;
        heap[i] = heap[c]; i = c;
    }
    heap[i] = last;
    return top;
}

static int do_read(const piece_t *p, char *bounce) {
    if (p2p_fd >= 0) {
        struct p2p_read r = { p->fd, p2p_id, (uint64_t)p->off, (uint64_t)p->len, (uint64_t)p->dst, 0 };
        int rc;
        do { rc = ioctl(p2p_fd, ioc_read, &r); } while (rc < 0 && errno == EINTR);
        if (rc < 0) return errno ? errno : EIO;
        return r.result < p->len ? EIO : 0;
    }
    long want = (p->len + 4095) & ~4095L, got = 0;
    while (got < want) {
        ssize_t r = pread(p->fd, bounce + got, want - got, p->off + got);
        if (r < 0) { if (errno == EINTR) continue; return errno; }
        if (r == 0) return EIO;
        got += r;
    }
    memcpy((void *)(intptr_t)p->dst, bounce, p->len);
    return 0;
}

static void *reader(void *arg) {
    (void)arg;
    char *bounce = NULL;
    if (p2p_fd < 0) {
        bounce = mmap(NULL, bounce_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (bounce == MAP_FAILED) return NULL;
    }
    pthread_mutex_lock(&mu);
    for (;;) {
        while (!hn) pthread_cond_wait(&cv_work, &mu);
        ent_t e = hpop();
        fetch_t *f = &F[e.idx];
        if (f->h != e.h) continue;              /* cancelled */
        if (!f->started) { f->started = 1; f->t_start = now(); }
        piece_t p = f->pc[e.k];
        pthread_mutex_unlock(&mu);
        int err = (p2p_fd < 0 && ((p.len + 4095) & ~4095L) > bounce_bytes) ? EINVAL
                                                                     : do_read(&p, bounce);
        pthread_mutex_lock(&mu);
        if (err && !f->err) f->err = err;
        if (--f->left == 0) {
            f->t_done = now();
            if (dq_n == dq_cap) {
                int nc = dq_cap ? 2 * dq_cap : 256;
                dq = realloc(dq, nc * sizeof(done_t));   /* tiny; failure is fatal anyway */
                dq_cap = nc;
            }
            dq[dq_n++] = (done_t){ f->h, f->err, f->t_start, f->t_done };
            pthread_cond_signal(&cv_done);
        }
    }
    return NULL;
}

int ds41r_init(int n_threads, int pfd, unsigned id, unsigned long ioc, long bounce) {
    if (inited) return -EBUSY;
    p2p_fd = pfd; p2p_id = id; ioc_read = ioc; bounce_bytes = (bounce + 4095) & ~4095L;
    for (int i = 0; i < CAP; i++) freel[i] = CAP - 1 - i;
    nfree = CAP;
    for (int i = 0; i < n_threads; i++) {
        pthread_t t;
        pthread_attr_t a;
        pthread_attr_init(&a);
        pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
        int rc = pthread_create(&t, &a, reader, NULL);
        pthread_attr_destroy(&a);
        if (rc) return -rc;
    }
    inited = 1;
    return 0;
}

/* Queue a fetch of n pieces at priority prio (lower first); returns its handle, or < 0. */
int64_t ds41r_submit(int prio, int n, const int *fds, const int64_t *offs, const int64_t *lens,
                     const int64_t *dsts) {
    if (n < 1 || n > MAXP) return -EINVAL;
    pthread_mutex_lock(&mu);
    if (!nfree) { pthread_mutex_unlock(&mu); return -ENOSPC; }
    int idx = freel[--nfree];
    int64_t h = (++gen << 12) | idx;
    fetch_t *f = &F[idx];
    f->h = h; f->n = f->left = n; f->started = f->err = 0; f->t_start = f->t_done = 0;
    for (int k = 0; k < n; k++)
        f->pc[k] = (piece_t){ fds[k], offs[k], lens[k], dsts[k] };
    for (int k = 0; k < n; k++) {
        if (hpush((ent_t){ prio, ++seq, h, idx, k })) {   /* out of memory: drop the fetch */
            f->h = 0; freel[nfree++] = idx;
            pthread_mutex_unlock(&mu);
            return -ENOMEM;
        }
    }
    pthread_cond_broadcast(&cv_work);
    pthread_mutex_unlock(&mu);
    return h;
}

/* 1: cancelled (no piece had started; no completion will be reported). 0: too late. */
int ds41r_cancel(int64_t h) {
    int r = 0, idx = (int)(h & (CAP - 1));
    pthread_mutex_lock(&mu);
    if (F[idx].h == h && !F[idx].started) { F[idx].h = 0; freel[nfree++] = idx; r = 1; }
    pthread_mutex_unlock(&mu);
    return r;
}

/* Wait for finished fetches; returns how many were written (at most max). */
int ds41r_wait(int64_t *hs, int *errs, double *ts, double *td, int max) {
    pthread_mutex_lock(&mu);
    while (!dq_n) pthread_cond_wait(&cv_done, &mu);
    int n = dq_n < max ? dq_n : max;
    for (int i = 0; i < n; i++) {
        hs[i] = dq[i].h; errs[i] = dq[i].err; ts[i] = dq[i].ts; td[i] = dq[i].td;
        int idx = (int)(dq[i].h & (CAP - 1));
        F[idx].h = 0; freel[nfree++] = idx;
    }
    memmove(dq, dq + n, (dq_n - n) * sizeof(done_t));
    dq_n -= n;
    pthread_mutex_unlock(&mu);
    return n;
}
"""

_lib = None


def _build():
    global _lib
    if _lib is not None:
        return _lib
    d = tempfile.mkdtemp(prefix="ds41_nread_")
    src, so = os.path.join(d, "nr.c"), os.path.join(d, "nr.so")
    with open(src, "w") as fh:
        fh.write(_SRC)
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", so, src], check=True,
                   capture_output=True, timeout=120)
    lib = ctypes.CDLL(so)
    lib.ds41r_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_ulong,
                               ctypes.c_long]
    lib.ds41r_init.restype = ctypes.c_int
    p64 = ctypes.POINTER(ctypes.c_int64)
    lib.ds41r_submit.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), p64,
                                 p64, p64]
    lib.ds41r_submit.restype = ctypes.c_int64
    lib.ds41r_cancel.argtypes = [ctypes.c_int64]
    lib.ds41r_cancel.restype = ctypes.c_int
    pd = ctypes.POINTER(ctypes.c_double)
    lib.ds41r_wait.argtypes = [p64, ctypes.POINTER(ctypes.c_int), pd, pd, ctypes.c_int]
    lib.ds41r_wait.restype = ctypes.c_int
    _lib = lib
    return lib


class NativeReader:
    """One per process. p2p: a p2p.P2PBuffer (pieces DMA into it; dst = byte offset in it),
    or None (O_DIRECT reads into a per-thread bounce buffer of bounce_bytes, then copied to
    dst = a host address)."""

    MAX_DONE = 64

    def __init__(self, n_threads: int, p2p=None, bounce_bytes: int = 0):
        self.lib = _build()
        if p2p is not None:
            from .p2p import _IOC_READ
            rc = self.lib.ds41r_init(n_threads, p2p.dev_fd, p2p.id, _IOC_READ, 0)
        else:
            rc = self.lib.ds41r_init(n_threads, -1, 0, 0, bounce_bytes)
        if rc:
            raise OSError(-rc, f"native reader init failed: {os.strerror(-rc)}")
        n = self.MAX_DONE
        self._hs = (ctypes.c_int64 * n)()
        self._errs = (ctypes.c_int * n)()
        self._ts = (ctypes.c_double * n)()
        self._td = (ctypes.c_double * n)()

    def submit(self, prio: int, fds: list, offs: list, lens: list, dsts: list) -> int:
        n = len(fds)
        h = self.lib.ds41r_submit(prio, n, (ctypes.c_int * n)(*fds), (ctypes.c_int64 * n)(*offs),
                                  (ctypes.c_int64 * n)(*lens), (ctypes.c_int64 * n)(*dsts))
        if h < 0:
            raise OSError(-h, f"native reader submit failed: {os.strerror(-h)}")
        return h

    def cancel(self, h: int) -> bool:
        return bool(self.lib.ds41r_cancel(h))

    def wait(self) -> list:
        """Block (GIL released) until fetches finish: [(handle, errno, t_start, t_done)],
        times on time.perf_counter()'s clock (CLOCK_MONOTONIC)."""
        n = self.lib.ds41r_wait(self._hs, self._errs, self._ts, self._td, self.MAX_DONE)
        return [(self._hs[i], self._errs[i], self._ts[i], self._td[i]) for i in range(n)]
