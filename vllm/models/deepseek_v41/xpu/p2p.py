# SPDX-License-Identifier: Apache-2.0
"""NVMe -> VRAM peer-to-peer reads for the DeepSeek V4.1 expert streamer.

A P2P buffer is device memory allocated through Level Zero as an exportable
dma-buf (_ds41_p2p.so, csrc/xpu/ds41_p2p.cpp), registered with the p2pvram
kernel module (github.com/gpneurologic/xe-nvme-p2p, /dev/p2pvram), and wrapped
as a torch uint8 tensor (DLPack). `read()` makes the NVMe drive DMA a file
range straight into it: no host RAM, no CPU copy. Reads are ioctls through
ctypes, which releases the GIL, so reader threads run them in parallel.
"""

import ctypes
import os
import re

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEV = "/dev/p2pvram"
_MAX_SEGS = 64


class _Register(ctypes.Structure):
    _fields_ = [("dmabuf_fd", ctypes.c_int32), ("id", ctypes.c_uint32),
                ("gpu_bdf", ctypes.c_char * 16), ("client_bdf", ctypes.c_char * 16),
                ("size", ctypes.c_uint64), ("usable", ctypes.c_uint64),
                ("first_unusable", ctypes.c_uint64), ("n_segs", ctypes.c_uint32),
                ("n_new_ranges", ctypes.c_uint32),
                ("seg_bar_off", ctypes.c_uint64 * _MAX_SEGS), ("seg_len", ctypes.c_uint64 * _MAX_SEGS)]


class _Read(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int32), ("id", ctypes.c_uint32), ("file_off", ctypes.c_uint64),
                ("len", ctypes.c_uint64), ("buf_off", ctypes.c_uint64), ("result", ctypes.c_int64)]


def _ioc(d: int, nr: int, size: int) -> int:
    return (d << 30) | (size << 16) | (ord("P") << 8) | nr


_IOC_REGISTER = _ioc(3, 1, ctypes.sizeof(_Register))
_IOC_UNREGISTER = _ioc(1, 2, 4)
_IOC_READ = _ioc(3, 3, ctypes.sizeof(_Read))

_libc = ctypes.CDLL(None, use_errno=True)
_libc.ioctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p]
_libc.ioctl.restype = ctypes.c_int


# DLPack (legacy DLManagedTensor) for wrapping the Level Zero pointer as a tensor
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p),
                             ("deleter", _DELETER)]
_kDLOneAPI = 14
_noop_deleter = _DELETER(lambda p: None)
_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.restype = ctypes.py_object
_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

_lib = None


def _load_lib():
    global _lib
    if _lib is None:
        path = os.environ.get("VLLM_DS41_P2P_LIB") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_ds41_p2p.so")
        L = ctypes.CDLL(path)
        L.ds41_p2p_alloc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p),
                                     ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]
        L.ds41_p2p_alloc.restype = ctypes.c_int
        L.ds41_p2p_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.ds41_p2p_free.restype = ctypes.c_int
        _lib = L
    return _lib


def available() -> bool:
    return os.path.exists(_DEV)


def nvme_bdf_of(path: str) -> str | None:
    """PCI address of the NVMe controller holding `path` (via /sys/dev/block)."""
    st = os.stat(path)
    try:
        real = os.path.realpath(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    except OSError:
        return None
    found = re.findall(r"([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])", real)
    return found[-1] if found else None


class P2PBuffer:
    """`nbytes` of VRAM on `device` that NVMe reads can land in directly."""

    def __init__(self, device: torch.device, nbytes: int, client_bdf: str):
        lib = _load_lib()
        nbytes = (nbytes + (2 << 20) - 1) & ~((2 << 20) - 1)
        q = torch.xpu.current_stream(device).sycl_queue
        ptr, fd = ctypes.c_void_p(), ctypes.c_int(-1)
        err = ctypes.create_string_buffer(256)
        rc = lib.ds41_p2p_alloc(q, nbytes, ctypes.byref(ptr), ctypes.byref(fd), err, 256)
        if rc:
            raise RuntimeError(f"P2P buffer allocation failed: {err.value.decode()}")
        self._queue, self.ptr, self.nbytes = q, ptr.value, nbytes
        self.dev_fd = os.open(_DEV, os.O_RDWR | os.O_CLOEXEC)
        reg = _Register(dmabuf_fd=fd.value, client_bdf=client_bdf.encode())
        rc = _libc.ioctl(self.dev_fd, _IOC_REGISTER, ctypes.addressof(reg))
        e = ctypes.get_errno()
        os.close(fd.value)
        if rc:
            os.close(self.dev_fd)
            lib.ds41_p2p_free(q, self.ptr)
            raise OSError(e, f"p2pvram register failed: {os.strerror(e)}")
        if reg.first_unusable < nbytes:
            os.close(self.dev_fd)   # releases the registration
            lib.ds41_p2p_free(q, self.ptr)
            raise RuntimeError(f"P2P buffer only usable up to byte {reg.first_unusable} of {nbytes}")
        self.id = reg.id
        self.gpu_bdf = reg.gpu_bdf.decode()
        # torch tensor over the same memory
        self._shape = (ctypes.c_int64 * 1)(nbytes)
        mt = _DLManagedTensor()
        mt.dl_tensor.data = self.ptr
        index = device.index if device.index is not None else torch.xpu.current_device()
        mt.dl_tensor.device = _DLDevice(_kDLOneAPI, index)
        mt.dl_tensor.ndim = 1
        mt.dl_tensor.dtype = _DLDataType(1, 8, 1)
        mt.dl_tensor.shape = self._shape
        mt.dl_tensor.strides = None
        mt.dl_tensor.byte_offset = 0
        mt.manager_ctx = None
        mt.deleter = _noop_deleter
        self._mt = mt
        self.tensor = torch.utils.dlpack.from_dlpack(
            _capsule_new(ctypes.addressof(mt), b"dltensor", None))
        if self.tensor.data_ptr() != self.ptr or self.tensor.device.type != "xpu":
            raise RuntimeError("DLPack wrap of the P2P buffer gave a different pointer/device")
        logger.info("DeepSeek V4.1 stream: P2P buffer %d MiB on %s (GPU %s, NVMe %s)",
                    nbytes >> 20, device, self.gpu_bdf, client_bdf)

    def read(self, fd: int, file_off: int, length: int, buf_off: int,
             min_len: int | None = None) -> int:
        """O_DIRECT read of [file_off, file_off+length) into the buffer at buf_off
        (all 4 KiB aligned). Returns bytes read; raises on error. With min_len a
        shorter read is accepted when it covers min_len bytes (the aligned length
        can run past the end of the file)."""
        r = _Read(fd=fd, id=self.id, file_off=file_off, len=length, buf_off=buf_off)
        rc = _libc.ioctl(self.dev_fd, _IOC_READ, ctypes.addressof(r))
        need = length if min_len is None else min_len
        if rc or r.result < need:
            e = ctypes.get_errno()
            raise OSError(e, f"P2P read failed: rc {rc} result {r.result} ({os.strerror(e)})")
        return r.result

    def close(self) -> None:
        """Unregister (closing the device releases the pin) and free the VRAM.
        Tensors made from `tensor` must no longer be in use."""
        if getattr(self, "dev_fd", None) is None:
            return
        self.tensor = None
        os.close(self.dev_fd)
        self.dev_fd = None
        _load_lib().ds41_p2p_free(self._queue, self.ptr)
