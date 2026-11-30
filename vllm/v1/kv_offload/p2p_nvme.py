# SPDX-License-Identifier: Apache-2.0
"""KV offloading to NVMe, restored into VRAM with peer-to-peer DMA.

Use with the OffloadingConnector:
    --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
      "kv_connector_extra_config": {"spec_name": "P2PNVMeOffloadingSpec",
        "spec_module_path": "vllm.v1.kv_offload.p2p_nvme",
        "roots": ["/bench/kvstore-a", "/bench/kvstore-b"], "bytes_per_root": 300e9}}'

- Files: one per offloaded chunk, per rank, laid out like the stock filesystem tier
  (<root>/<model>_<hash>_r<rank>/<hhh>/<hh>_g<group>/<hash>.bin), with each chunk on one
  of the roots chosen from its hash, so a long prefix is spread over all the drives.
- Stores: device -> pinned host buffer -> file (tmp + rename). Stores are small and async.
- Loads: the whole file is read with p2pvram straight into a VRAM staging slot (no host
  RAM), then copied device-to-device into the KV blocks on a side stream.
- The scheduler-side manager keeps an LRU index of the stored chunks, rebuilt from the
  files at startup (stored KV survives restarts), and deletes the least recently used
  chunks when a root goes over bytes_per_root.
Extra options: io_threads (8), slot_mb (16), slots_per_drive (4): 128 MiB of VRAM staging per
card with two drives (the KV pool is allocated first, so this must stay small). dtype_tag: a
fixed KV dtype name for the folder hash, needed for DeepSeek V4 (its workers switch the KV
dtype to fp8_ds_mla after the scheduler made its config, so the folders would differ).
"""

import copy
import os
import threading
import time
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Collection

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    LookupResult,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    StoreTrigger,
    get_offload_block_hash,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import FileOp, FSLoadStoreSpec, ThreadPoolFSWorker

logger = init_logger(__name__)

_ALIGN = 4096


def _root_index(key: OffloadKey, n: int) -> int:
    return int.from_bytes(get_offload_block_hash(key)[:4], "big") % n


class StripedFileMapper:
    """FileMapper over several roots: each key lives under one root, chosen from its hash."""

    def __init__(self, mappers: list[FileMapper]):
        self.mappers = mappers
        self.rank = mappers[0].rank

    def root_of(self, key: OffloadKey) -> int:
        return _root_index(key, len(self.mappers))

    def get_file_name(self, key: OffloadKey) -> str:
        return self.mappers[self.root_of(key)].get_file_name(key)

    def for_rank(self, rank: int) -> "StripedFileMapper":
        ms = []
        for m in self.mappers:
            c = copy.copy(m)
            c.rank = rank
            ms.append(c)
        return StripedFileMapper(ms)


def _key_from_path(path: str) -> OffloadKey | None:
    """<...>/<hhh>/<hh>_g<group>/<hash>.bin -> OffloadKey (block hash + group index)."""
    name = os.path.basename(path)
    if not name.endswith(".bin"):
        return None
    parent = os.path.basename(os.path.dirname(path))
    if "_g" not in parent:
        return None
    try:
        h = bytes.fromhex(name[:-4])
        g = int(parent.rsplit("_g", 1)[1])
    except ValueError:
        return None
    return OffloadKey(h + g.to_bytes(4, "big", signed=False))


class NVMeDiskManager(OffloadingManager):
    """LRU index of the chunks on disk, with a byte budget per root."""

    def __init__(self, mapper: StripedFileMapper, world_size: int, bytes_per_root: float):
        self._ranks = [mapper.for_rank(r) for r in range(world_size)]
        self._n_roots = len(mapper.mappers)
        self._cap = int(bytes_per_root)
        self._lock = threading.Lock()
        self._lru: OrderedDict[OffloadKey, tuple[int, int]] = OrderedDict()  # key -> (root, bytes)
        self._pending: dict[OffloadKey, int] = {}  # being stored -> root
        self._pinned: dict[OffloadKey, int] = {}  # being loaded -> count
        self._used = [0] * self._n_roots
        self._deleter = _Deleter()
        self._scanned = False
        threading.Thread(target=self._scan, daemon=True, name="kv-nvme-scan").start()

    @property
    def lock(self):
        return self._lock

    # -- disk scan at startup (the index is rebuilt from the files) --
    def _scan(self):
        t0 = time.time()
        found: dict[OffloadKey, list] = {}
        for rk in self._ranks:
            for ri, m in enumerate(rk.mappers):
                top = f"{m.base_path}_r{m.rank}"
                if not os.path.isdir(top):
                    continue
                for d1 in os.scandir(top):
                    if not d1.is_dir():
                        continue
                    for d2 in os.scandir(d1.path):
                        if not d2.is_dir():
                            continue
                        for f in os.scandir(d2.path):
                            if not f.name.endswith(".bin"):
                                continue  # .tmp leftovers are ignored
                            key = _key_from_path(f.path)
                            if key is None:
                                continue
                            st = f.stat()
                            e = found.setdefault(key, [ri, 0, 0.0])
                            e[1] += st.st_size
                            e[2] = max(e[2], st.st_atime, st.st_mtime)
        with self._lock:
            for key, (ri, size, when) in sorted(found.items(), key=lambda kv: kv[1][2]):
                if key in self._lru or key in self._pending:
                    continue
                self._lru[key] = (ri, size)
                self._lru.move_to_end(key, last=False)  # older than anything seen this run
                self._used[ri] += size
            self._scanned = True
            self._evict()
        logger.info("KV NVMe offload: index rebuilt from disk, %d chunks, %.1f GB per root %s "
                    "(%.1f s)", len(found), sum(self._used) / 1e9,
                    [round(u / 1e9, 1) for u in self._used], time.time() - t0)

    def _paths(self, key: OffloadKey) -> list[str]:
        return [rk.get_file_name(key) for rk in self._ranks]

    def _evict(self):
        """Delete least recently used chunks while a root is over its budget (lock held)."""
        for ri in range(self._n_roots):
            if self._used[ri] <= self._cap:
                continue
            for key in list(self._lru):
                if self._used[ri] <= self._cap:
                    break
                root, size = self._lru[key]
                if root != ri or key in self._pinned:
                    continue
                del self._lru[key]
                self._used[ri] -= size
                self._deleter.delete(self._paths(key))

    # -- OffloadingManager --
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self._lru:
            return LookupResult.HIT
        if key in self._pending:
            return LookupResult.HIT_PENDING
        if not self._scanned:
            # still scanning: answer from the disk directly
            paths = self._paths(key)
            sizes = [os.path.getsize(p) for p in paths if os.path.exists(p)]
            if sizes:
                ri = _root_index(key, self._n_roots)
                self._lru[key] = (ri, sum(sizes))
                self._used[ri] += sum(sizes)
                return LookupResult.HIT
        return LookupResult.MISS

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> FSLoadStoreSpec:
        for k in keys:
            self._pinned[k] = self._pinned.get(k, 0) + 1
            if k in self._lru:
                self._lru.move_to_end(k)
        return FSLoadStoreSpec(list(keys))

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        for k in keys:
            n = self._pinned.get(k, 0) - 1
            if n > 0:
                self._pinned[k] = n
            else:
                self._pinned.pop(k, None)

    def prepare_store(self, keys: Collection[OffloadKey], req_context: ReqContext, *,
                      trigger: StoreTrigger) -> PrepareStoreOutput | None:
        todo = []
        for k in keys:
            if k in self._lru:
                self._lru.move_to_end(k)
            elif k not in self._pending:
                self._pending[k] = _root_index(k, self._n_roots)
                todo.append(k)
        return PrepareStoreOutput(keys_to_store=todo, store_spec=FSLoadStoreSpec(todo),
                                  evicted_keys=[])

    def complete_store(self, keys: Collection[OffloadKey], req_context: ReqContext, *,
                       trigger: StoreTrigger, success: bool = True):
        for k in keys:
            ri = self._pending.pop(k, None)
            if ri is None:
                continue
            paths = self._paths(k)
            sizes = [os.path.getsize(p) for p in paths if os.path.exists(p)]
            if success and sizes:
                self._lru[k] = (ri, sum(sizes))
                self._used[ri] += sum(sizes)
            else:
                self._deleter.delete(paths)
        self._evict()

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def reset_cache(self) -> None:
        for k in list(self._lru):
            if k not in self._pinned:
                root, size = self._lru.pop(k)
                self._used[root] -= size
                self._deleter.delete(self._paths(k))


class _Deleter:
    """Deletes evicted files on a background thread (the scheduler never waits on unlink)."""

    def __init__(self):
        self._q: list[list[str]] = []
        self._cv = threading.Condition()
        threading.Thread(target=self._run, daemon=True, name="kv-nvme-delete").start()

    def delete(self, paths: list[str]):
        with self._cv:
            self._q.append(paths)
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                while not self._q:
                    self._cv.wait()
                batch, self._q = self._q, []
            for paths in batch:
                for p in paths:
                    try:
                        os.unlink(p)
                    except FileNotFoundError:
                        pass
                    except OSError as e:
                        logger.warning("KV NVMe offload: could not delete %s: %s", p, e)


class P2PNVMeWorker(ThreadPoolFSWorker):
    """Per-rank I/O: P2P reads into a VRAM staging slot, device copies into the KV blocks."""

    def __init__(self, mapper: StripedFileMapper, block_size_factor: int,
                 kv_caches: CanonicalKVCaches, roots: list[str], io_threads: int,
                 slot_bytes: int, slots_per_drive: int):
        from vllm.models.deepseek_v41.xpu import p2p

        device = torch.device("xpu", torch.xpu.current_device())
        super().__init__(file_mapper=mapper, block_size_factor=block_size_factor,
                         device=device, max_io_threads=io_threads)
        self._mapper = mapper
        self._device = device
        self._slot = slot_bytes
        # flat uint8 views of the KV storages, for raw-pointer copies
        stor = {}
        for t in kv_caches.tensors:
            s = t.tensor.untyped_storage()
            stor[s.data_ptr()] = s
        self._bases = sorted(stor)
        self._flats = []
        for b in self._bases:
            s = stor[b]
            self._flats.append(torch.empty(0, dtype=torch.uint8, device=device).set_(s))
        # one staging buffer per drive (P2P buffers are registered per NVMe device)
        self._drive_of_root: list[str] = []
        self._bufs: dict[str, object] = {}
        self._free: dict[str, "queue.Queue"] = {}
        import queue

        for r in roots:
            bdf = p2p.nvme_bdf_of(r)
            if bdf is None:
                raise RuntimeError(f"KV NVMe offload: {r} is not on an NVMe drive")
            self._drive_of_root.append(bdf)
            if bdf not in self._bufs:
                self._bufs[bdf] = p2p.P2PBuffer(device, slot_bytes * slots_per_drive, bdf)
                q = queue.Queue()
                for i in range(slots_per_drive):
                    q.put(i)
                self._free[bdf] = q
        self._tls = threading.local()
        logger.info("KV NVMe offload worker rank %d: roots %s on drives %s, %d x %d MiB VRAM "
                    "staging per drive, %d I/O threads", mapper.rank, roots, self._drive_of_root,
                    slots_per_drive, slot_bytes >> 20, io_threads)

    def _dev(self, ptr: int, size: int) -> torch.Tensor:
        i = bisect_right(self._bases, ptr) - 1
        off = ptr - self._bases[i]
        flat = self._flats[i]
        assert i >= 0 and off + size <= flat.numel(), "pointer outside the KV cache"
        return flat[off: off + size]

    def _stream(self):
        s = getattr(self._tls, "stream", None)
        if s is None:
            s = self._tls.stream = torch.xpu.Stream(self._device)
        return s

    def _host(self, n: int) -> torch.Tensor:
        h = getattr(self._tls, "host", None)
        if h is None or h.numel() < n:
            h = self._tls.host = torch.empty(max(n, 16 << 20), dtype=torch.uint8, pin_memory=True)
        return h

    def write_block(self, file_path: str, ops: list[FileOp]) -> None:
        total = max(op.file_offset + op.size_bytes for op in ops)
        host = self._host(total)
        s = self._stream()
        with torch.xpu.stream(s):
            for op in ops:
                host[op.file_offset: op.file_offset + op.size_bytes].copy_(
                    self._dev(op.device_ptr, op.size_bytes), non_blocking=True)
        s.synchronize()
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        tmp = f"{file_path}.{threading.get_ident()}.tmp"
        mv = memoryview(host[:total].numpy())
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o644)
        try:
            done = 0
            while done < total:
                done += os.write(fd, mv[done:])
        finally:
            os.close(fd)
        os.replace(tmp, file_path)

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        total = max(op.file_offset + op.size_bytes for op in ops)
        bdf = self._drive_of_root[self._mapper.root_of(_key_from_path(file_path))]
        buf, fq = self._bufs[bdf], self._free[bdf]
        slot = fq.get()
        s = self._stream()
        try:
            fd = os.open(file_path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # dirty pages from the store
                base = slot * self._slot
                win = 0
                while win < total:  # files larger than a slot go in slot-sized windows
                    n = min(self._slot, total - win)
                    buf.read(fd, win, (n + _ALIGN - 1) // _ALIGN * _ALIGN, base, min_len=n)
                    with torch.xpu.stream(s):
                        for op in ops:
                            a = max(op.file_offset, win)
                            b = min(op.file_offset + op.size_bytes, win + n)
                            if a >= b:
                                continue
                            dst = self._dev(op.device_ptr + (a - op.file_offset), b - a)
                            dst.copy_(buf.tensor[base + a - win: base + b - win], non_blocking=True)
                    s.synchronize()  # the slot is reused for the next window / read
                    win += n
            finally:
                os.close(fd)
        finally:
            fq.put(slot)

    def shutdown_backend(self) -> None:
        for b in self._bufs.values():
            b.close()


class P2PNVMeOffloadingSpec(OffloadingSpec):
    def __init__(self, config):
        super().__init__(config)
        ec = self.extra_config
        self.roots = list(ec.get("roots") or [])
        if not self.roots:
            raise ValueError("P2PNVMeOffloadingSpec needs 'roots' (one directory per drive)")
        self.bytes_per_root = float(ec.get("bytes_per_root", 300e9))
        self.io_threads = int(ec.get("io_threads", 8))
        self.slot_bytes = int(ec.get("slot_mb", 16)) << 20
        self.slots_per_drive = int(ec.get("slots_per_drive", 4))
        self.dtype_tag = str(ec.get("dtype_tag") or "")
        self._manager = None
        self._worker = None

    def _mapper(self, role: str = "") -> StripedFileMapper:
        fms = [FileMapper.from_offloading_spec(r, self, self.blocks_per_chunk) for r in self.roots]
        if self.dtype_tag:
            # The folder name hashes the KV dtype, which some models change in the workers
            # after the scheduler made its config (DeepSeek V4: "auto" -> fp8_ds_mla), so the
            # two sides would use different folders. A fixed tag keeps them the same.
            for r, fm in zip(self.roots, fms):
                fm.fields["dtype"] = self.dtype_tag
                fm.base_path = FileMapper._compute_base_path(r, fm.fields)
        m = StripedFileMapper(fms)
        if os.environ.get("VLLM_KV_NVME_DEBUG") == "1":
            import hashlib
            import json
            f0 = m.mappers[0]
            logger.info("KV NVMe offload %s: base %s fields %s", role, f0.base_path,
                        {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:8]
                         for k, v in f0.fields.items()})
            for i, g in enumerate(f0.fields.get("kv_cache_groups", [])):
                logger.info("KV NVMe offload %s: group %d tokens_per_block %s, %d layers, first %s",
                            role, i, g.get("tokens_per_block"), len(g.get("layer_names", [])),
                            list(g.get("layer_names", []))[:3])
        return m

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            p = self.config.parallel
            world = p.tp_size * p.pp_size * p.pcp_size * p.dcp_size
            self._manager = NVMeDiskManager(self._mapper("manager"), world, self.bytes_per_root)
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            self._worker = P2PNVMeWorker(self._mapper("worker"), self.blocks_per_chunk, kv_caches,
                                         self.roots, self.io_threads, self.slot_bytes,
                                         self.slots_per_drive)
        return self._worker
