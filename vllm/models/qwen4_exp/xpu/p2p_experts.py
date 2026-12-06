# SPDX-License-Identifier: Apache-2.0
"""Load Flash Next's routed experts straight from NVMe into VRAM at startup.

With VLLM_QWEN4_P2P_EXPERTS=1 (and /dev/p2pvram present) the normal safetensors
iterator skips the main model's routed experts. They are read instead with
peer-to-peer DMA (p2pvram, see deepseek_v41/xpu/p2p.py) into a VRAM staging
buffer, one read per run of this rank's experts, and handed to the regular
weight loaders as GPU tensors, so their placement and later conversions are
exactly the normal path; only the source is VRAM instead of a host mmap, and
nothing passes through host RAM.

Reads run ahead in reader threads (the ioctl releases the GIL). A staging slot
is reused only after the device copies issued from it have finished (an XPU
event recorded once the loaders consumed its tensors).
Env: VLLM_QWEN4_P2P_EXPERTS=1, VLLM_QWEN4_P2P_SLOT_MB (32), VLLM_QWEN4_P2P_SLOTS (8 per drive),
VLLM_QWEN4_P2P_THREADS (4 per drive).
"""

import json
import os
import queue
import re
import struct
import threading
import time
from collections.abc import Iterator

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENV = "VLLM_QWEN4_P2P_EXPERTS"
_EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.")
_DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16,
    "I32": torch.int32, "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16,
    "F32": torch.float32, "F64": torch.float64, "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
_ALIGN = 4096
_MERGE_GAP = 256 << 10  # read across gaps up to this size to merge neighbouring runs


def enabled() -> bool:
    if os.environ.get(_ENV, "0") in ("", "0"):
        return False
    from vllm.models.deepseek_v41.xpu import p2p

    if not p2p.available():
        logger.warning_once("%s=1 but /dev/p2pvram is missing: loading experts normally", _ENV)
        return False
    return True


def is_p2p_expert(name: str) -> bool:
    """Checkpoint tensors this loader reads (the main model's routed experts)."""
    return _EXPERT_RE.match(name) is not None


def _local_experts(model: torch.nn.Module) -> dict[int, set[int]]:
    """Layer index -> global expert ids this rank holds (from each layer's expert map)."""
    out: dict[int, set[int]] = {}
    for name, m in model.named_modules():
        emm = getattr(m, "expert_map_manager", None)
        if emm is None:
            continue
        lname = getattr(m, "layer_name", None) or name
        if "mtp" in lname:
            continue
        mm = re.search(r"layers\.(\d+)\.mlp", lname)
        if mm is None:
            continue
        emap = getattr(emm, "_expert_map", None)
        if emap is None:
            n = getattr(emm, "global_num_experts", None) or getattr(m, "global_num_experts", None)
            if n is None:
                raise RuntimeError(f"P2P expert loader: no expert count for {lname}")
            ids = set(range(int(n)))
        else:
            ids = {i for i, v in enumerate(emap.tolist()) if v >= 0}
        out[int(mm.group(1))] = ids
    return out


def _header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def _plan(model_dir: str, local: dict[int, set[int]], slot: int):
    """Reads [(file, aligned_off, aligned_len, [(name, dtype, shape, off_in_read, nbytes)])]."""
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        files = sorted(set(json.load(open(idx))["weight_map"].values()))
    else:
        files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    reads = []
    for fn in files:
        path = os.path.join(model_dir, fn)
        base, hdr = _header(path)
        ts = []
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            m = _EXPERT_RE.match(name)
            if m is None:
                continue
            layer, eid = int(m.group(1)), int(m.group(2))
            if layer not in local or eid not in local[layer]:
                continue
            b, e = info["data_offsets"]
            ts.append((base + b, base + e, name, info["dtype"], tuple(info["shape"])))
        ts.sort()
        run: list = []
        for t in ts:
            if run and (t[0] - run[-1][1] <= _MERGE_GAP) and (
                    (t[1] - (run[0][0] // _ALIGN * _ALIGN)) + _ALIGN <= slot):
                run.append(t)
                continue
            if run:
                reads.append(_mk_read(path, run))
            run = [t]
        if run:
            reads.append(_mk_read(path, run))
    return reads


def _mk_read(path, run):
    a0 = run[0][0] // _ALIGN * _ALIGN
    end = run[-1][1]
    length = (end - a0 + _ALIGN - 1) // _ALIGN * _ALIGN
    tensors = [(name, dt, shape, b - a0, e - b) for (b, e, name, dt, shape) in run]
    return (path, a0, length, tensors, end - a0)


def p2p_expert_weights(model: torch.nn.Module, model_dir: str) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (checkpoint name, VRAM tensor) for this rank's routed experts."""
    from vllm.models.deepseek_v41.xpu import p2p

    t0 = time.perf_counter()
    slot_bytes = int(os.environ.get("VLLM_QWEN4_P2P_SLOT_MB", "32")) << 20
    n_slots = int(os.environ.get("VLLM_QWEN4_P2P_SLOTS", "8"))
    n_threads = int(os.environ.get("VLLM_QWEN4_P2P_THREADS", "4"))
    local = _local_experts(model)
    if not local:
        raise RuntimeError("P2P expert loader: found no routed expert layers")
    reads = _plan(model_dir, local, slot_bytes)
    total = sum(r[2] for r in reads)
    device = torch.device("xpu", torch.xpu.current_device())

    # one staging buffer, slot pool and reader set per NVMe drive
    by_drive: dict[str, list[int]] = {}
    for i, r in enumerate(reads):
        bdf = p2p.nvme_bdf_of(r[0])
        if bdf is None:
            raise RuntimeError(f"P2P expert loader: no NVMe device found for {r[0]}")
        by_drive.setdefault(bdf, []).append(i)
    bufs: dict[str, object] = {}
    free: dict[str, queue.Queue] = {}
    for bdf in by_drive:
        bufs[bdf] = p2p.P2PBuffer(device, slot_bytes * n_slots, bdf)
        free[bdf] = queue.Queue()
        for s in range(n_slots):
            free[bdf].put((s, None))

    done = [threading.Event() for _ in reads]
    slot_of: list = [None] * len(reads)
    errors: list = []
    fds: dict[str, int] = {}
    fd_lock = threading.Lock()

    def fd_for(path):
        with fd_lock:
            if path not in fds:
                fds[path] = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
            return fds[path]

    def reader(bdf, order, counter, lock):
        buf, fq = bufs[bdf], free[bdf]
        try:
            while not errors:
                s, ev = fq.get()
                with lock:
                    if counter[0] >= len(order):
                        fq.put((s, ev))
                        return
                    i = order[counter[0]]
                    counter[0] += 1
                if ev is not None:
                    ev.synchronize()  # copies out of this slot have finished
                path, off, length, _, need = reads[i]
                buf.read(fd_for(path), off, length, s * slot_bytes, min_len=need)
                slot_of[i] = s
                done[i].set()
        except BaseException as e:  # surface in the consuming thread
            errors.append(e)
            for d in done:
                d.set()

    threads = []
    for bdf, order in by_drive.items():
        counter, lock = [0], threading.Lock()
        for _ in range(n_threads):
            t = threading.Thread(target=reader, args=(bdf, order, counter, lock), daemon=True,
                                 name=f"p2p-experts-{bdf}")
            t.start()
            threads.append(t)

    drive_of = {i: bdf for bdf, order in by_drive.items() for i in order}
    n_tensors = 0
    # Debug: VLLM_QWEN4_P2P_VERIFY=1 copies every expert tensor out of its staging slot the way
    # the loader does (a device copy) and compares it with a plain file read.
    verify = os.environ.get("VLLM_QWEN4_P2P_VERIFY") == "1"
    vfds: dict[str, int] = {}
    vstat = {"tensors": 0, "bad": 0, "bad_bytes": 0, "names": []}
    try:
        for i, (path, off, length, tensors, _need) in enumerate(reads):
            done[i].wait()
            if errors:
                raise errors[0]
            bdf, s = drive_of[i], slot_of[i]
            raw = bufs[bdf].tensor
            base = s * slot_bytes
            for name, dt, shape, o, nbytes in tensors:
                dtype = _DTYPES[dt]
                b = raw[base + o: base + o + nbytes]
                if (base + o) % dtype.itemsize:
                    b = b.clone()
                if verify:
                    if path not in vfds:
                        vfds[path] = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
                    want = os.pread(vfds[path], nbytes, off + o)
                    got = b.clone().cpu().numpy().tobytes()
                    vstat["tensors"] += 1
                    if got != want:
                        import numpy as _np
                        nb = int((_np.frombuffer(got, _np.uint8) != _np.frombuffer(want, _np.uint8)).sum())
                        vstat["bad"] += 1
                        vstat["bad_bytes"] += nb
                        if len(vstat["names"]) < 8:
                            vstat["names"].append(f"{name} ({nb} of {nbytes} bytes, slot {s})")
                yield name, b.view(dtype).view(shape)
                n_tensors += 1
            # the loaders have issued their copies for this slot's tensors
            ev = torch.xpu.Event()
            ev.record()
            free[bdf].put((s, ev))
        torch.xpu.synchronize()
    finally:
        errors.append(StopIteration())  # stop readers if we leave early
        for bdf in free:
            for _ in range(n_threads):
                free[bdf].put((0, None))
        for t in threads:
            t.join(timeout=30)
        torch.xpu.synchronize()
        for fd in fds.values():
            os.close(fd)
        for buf in bufs.values():
            buf.close()
    if verify:
        for fd in vfds.values():
            os.close(fd)
        logger.info("P2P expert verify: %d tensors checked, %d differ from the file (%d bytes); "
                    "first: %s", vstat["tensors"], vstat["bad"], vstat["bad_bytes"], vstat["names"])
    dt = time.perf_counter() - t0
    logger.info("P2P expert load: %d tensors, %.2f GiB in %d reads from %d drive(s) in %.2f s "
                "(%.1f GB/s)", n_tensors, total / 2**30, len(reads), len(by_drive), dt,
                total / dt / 1e9)
