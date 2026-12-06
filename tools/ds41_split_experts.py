#!/usr/bin/env python3
"""Split every routed expert of a streamed expert file (tools/ds41_repack_gguf.py layout) into
S slices along the intermediate dimension I, one slice per TP rank (expert-sliced streaming,
stream.py: layout "slices").

Slice c of expert (l, e) holds, in this order:
  gate rows [c*Is, (c+1)*Is)  (Is = I / S; GGUF rows over K = H, unchanged)
  up rows   [c*Is, (c+1)*Is)
  w2: for each of the H rows, the superblocks covering K in [c*Is, (c+1)*Is)
so h = x @ w13_slice.T is [gate_c | up_c] and the slice's down projection is the partial sum of
the full one over its K range: the S slices of an expert add up to the whole expert. No value
is requantized (rows and 256-wide superblocks are copied whole).

Slice (l, e, c) is at ((l * E + e) * S + c) * slice_block. When S * slice_block equals the
expert block (raw bytes divisible by S into 4 KiB multiples; true for IQ2_XXS + Q2_K with
I = 2304, S = 3: 3 x 3,317,760 = 9,953,280), the slices of an expert fill its old block, so the
new file is a permutation inside each block and has the same size.

usage: ds41_split_experts.py <src dir> <out dir> [--slices 3] [--threads 3] [--batch 4]
                             [--verify N]
Reads and writes with O_DIRECT (no page cache)."""
import argparse
import json
import mmap
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--slices", type=int, default=3)
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--batch", type=int, default=4, help="experts per read/write")
ap.add_argument("--verify", type=int, default=64, help="random experts re-read and checked")
ap.add_argument("--file", default=None, help="output file name (default <src stem>_s<S>.bin)")
a = ap.parse_args()

lay = json.load(open(os.path.join(a.src, "layout.json")))
S = a.slices
L, E, H, I = lay["layers"], lay["experts"], lay["hidden"], lay["inter"]
BLOCK, RAW = lay["block_bytes"], lay["raw_bytes"]
rb13, rb2 = lay["row_bytes"]["w13"], lay["row_bytes"]["w2"]
o13, o2 = lay["offsets"]["w13_weight"], lay["offsets"]["w2_weight"]
assert lay.get("slices", 1) == 1, "source is already sliced"
assert o13 == 0 and o2 == 2 * I * rb13 and RAW == o2 + H * rb2, lay
Is = I // S
assert I % S == 0 and Is % 256 == 0, (I, S)
n_sb = I // 256                      # w2 superblocks per row
assert rb2 % n_sb == 0, (rb2, n_sb)
sb = rb2 // n_sb                     # bytes per w2 superblock
cb = sb * (Is // 256)                # w2 bytes per row in one slice
SRAW = 2 * Is * rb13 + H * cb
SBLOCK = (SRAW + 4095) & ~4095
assert S * SBLOCK == BLOCK and SRAW == SBLOCK, (
    "slices do not tile the expert block; this tool needs S * slice_block == block",
    S, SBLOCK, BLOCK, SRAW)

stem = os.path.splitext(lay["file"])[0]
fname = a.file or f"{stem}_s{S}.bin"
out_lay = dict(lay)
out_lay.update({
    "slices": S, "inter": Is, "inter_full": I, "block_bytes": SBLOCK, "raw_bytes": SRAW,
    "offsets": {"w13_weight": 0, "w2_weight": 2 * Is * rb13},
    "row_bytes": {"w13": rb13, "w2": cb},
    "file": fname, "source": os.path.realpath(os.path.join(a.src, lay["file"])),
    "slice_order": "offset ((layer * experts + e) * slices + rank) * block_bytes",
})
os.makedirs(a.out, exist_ok=True)
src_path = os.path.join(a.src, lay["file"])
out_path = os.path.join(a.out, fname)
total = L * E * BLOCK
assert os.path.getsize(src_path) == total, (os.path.getsize(src_path), total)

src = os.open(src_path, os.O_RDONLY | os.O_DIRECT)
dst = os.open(out_path, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o664)
os.ftruncate(dst, total)


def permute(sv: np.ndarray, dv: np.ndarray) -> None:
    """One expert block sv (uint8 [BLOCK]) -> its S slices in dv (uint8 [BLOCK])."""
    w2 = sv[o2: o2 + H * rb2].reshape(H, rb2)
    g = Is * rb13
    for c in range(S):
        d = dv[c * SBLOCK: (c + 1) * SBLOCK]
        d[0:g] = sv[c * g: (c + 1) * g]                         # gate rows of slice c
        d[g:2 * g] = sv[I * rb13 + c * g: I * rb13 + (c + 1) * g]  # up rows of slice c
        d[2 * g: 2 * g + H * cb].reshape(H, cb)[:] = w2[:, c * cb: (c + 1) * cb]


local = threading.local()


def bufs():
    if not hasattr(local, "a"):
        n = a.batch * BLOCK
        local.ma, local.mb = mmap.mmap(-1, n), mmap.mmap(-1, n)
        local.a = np.frombuffer(local.ma, dtype=np.uint8)
        local.b = np.frombuffer(local.mb, dtype=np.uint8)
    return local.ma, local.mb, local.a, local.b


def pread_all(fd, mv, off):
    got = 0
    while got < len(mv):
        r = os.preadv(fd, [mv[got:]], off + got)
        if r <= 0:
            raise OSError(f"short read at {off + got}")
        got += r


def pwrite_all(fd, mv, off):
    put = 0
    while put < len(mv):
        r = os.pwritev(fd, [mv[put:]], off + put)
        if r <= 0:
            raise OSError(f"short write at {off + put}")
        put += r


def job(first: int) -> int:
    n = min(a.batch, L * E - first)
    ma, mb, av, bv = bufs()
    nb = n * BLOCK
    pread_all(src, memoryview(ma)[:nb], first * BLOCK)
    for j in range(n):
        permute(av[j * BLOCK: (j + 1) * BLOCK], bv[j * BLOCK: (j + 1) * BLOCK])
    pwrite_all(dst, memoryview(mb)[:nb], first * BLOCK)
    return n


t0 = time.time()
done = 0
last = t0
with ThreadPoolExecutor(a.threads) as ex:
    for n in ex.map(job, range(0, L * E, a.batch)):
        done += n
        if time.time() - last > 15:
            last = time.time()
            gb = done * BLOCK / 1e9
            print(f"{done}/{L * E} experts, {gb:.1f} GB, {gb / (last - t0):.2f} GB/s", flush=True)
os.fsync(dst)
dt = time.time() - t0
print(f"wrote {out_path}: {total / 1e9:.1f} GB in {dt:.0f} s ({total / 1e9 / dt:.2f} GB/s)",
      flush=True)

# verify: re-read random experts from both files and compare slice by slice
rng = random.Random(1234)
ma, mb = mmap.mmap(-1, BLOCK), mmap.mmap(-1, BLOCK)
sv, ov = np.frombuffer(ma, dtype=np.uint8), np.frombuffer(mb, dtype=np.uint8)
ref = np.empty(BLOCK, dtype=np.uint8)
bad = 0
picks = [0, L * E - 1] + [rng.randrange(L * E) for _ in range(a.verify)]
for gi in picks:
    pread_all(src, memoryview(ma), gi * BLOCK)
    pread_all(dst, memoryview(mb), gi * BLOCK)
    w2 = sv[o2: o2 + H * rb2].reshape(H, rb2)
    g = Is * rb13
    for c in range(S):
        sl = ov[c * SBLOCK: (c + 1) * SBLOCK]
        ok = (np.array_equal(sl[:g], sv[c * g:(c + 1) * g])
              and np.array_equal(sl[g:2 * g], sv[I * rb13 + c * g: I * rb13 + (c + 1) * g])
              and np.array_equal(sl[2 * g: 2 * g + H * cb].reshape(H, cb),
                                 w2[:, c * cb:(c + 1) * cb]))
        bad += not ok
print(f"verify: {len(picks)} experts x {S} slices, {bad} wrong", flush=True)
json.dump(out_lay, open(os.path.join(a.out, "layout.json"), "w"), indent=1)
print("layout:", json.dumps(out_lay), flush=True)
os.close(src)
os.close(dst)
raise SystemExit(1 if bad else 0)
