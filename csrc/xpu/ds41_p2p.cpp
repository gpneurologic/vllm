// ds41_p2p: Level Zero side of NVMe -> VRAM P2P reads for the DeepSeek V4.1 streamer.
//
// Allocates device memory in the context of the caller's sycl::queue (torch's
// stream), created exportable as a dma-buf, and returns the pointer and a dma-buf
// fd. The fd is handed to the p2pvram kernel module, which pins the buffer and
// lets O_DIRECT reads land in it. Loaded with ctypes, like _ds41_iq_mmvq.so.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
int fail(char *err, int len, const char *what, ze_result_t r) {
    if (err && len > 0) std::snprintf(err, len, "%s failed: 0x%x", what, static_cast<unsigned>(r));
    return static_cast<int>(r) ? static_cast<int>(r) : -1;
}
}  // namespace

extern "C" {

// Allocate `size` bytes of device memory (2 MiB aligned) that can be exported as a
// dma-buf. On success *ptr is a USM device pointer usable by torch on this queue's
// device and *fd a dma-buf fd (caller closes it).
int ds41_p2p_alloc(void *queue, uint64_t size, void **ptr, int *fd, char *err, int err_len) {
    sycl::queue &q = *static_cast<sycl::queue *>(queue);
    auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    auto dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());

    ze_external_memory_export_desc_t exp = {};
    exp.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
    exp.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
    ze_device_mem_alloc_desc_t desc = {};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    desc.pNext = &exp;
    void *p = nullptr;
    ze_result_t r = zeMemAllocDevice(ctx, &desc, size, 2u << 20, dev, &p);
    if (r != ZE_RESULT_SUCCESS) return fail(err, err_len, "zeMemAllocDevice(export dma-buf)", r);

    ze_external_memory_export_fd_t efd = {};
    efd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
    efd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
    efd.fd = -1;
    ze_memory_allocation_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    props.pNext = &efd;
    ze_device_handle_t owner = nullptr;
    r = zeMemGetAllocProperties(ctx, p, &props, &owner);
    if (r != ZE_RESULT_SUCCESS || efd.fd < 0) {
        zeMemFree(ctx, p);
        return fail(err, err_len, "zeMemGetAllocProperties(export fd)", r);
    }
    *ptr = p;
    *fd = efd.fd;
    return 0;
}

int ds41_p2p_free(void *queue, void *ptr) {
    sycl::queue &q = *static_cast<sycl::queue *>(queue);
    auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    return static_cast<int>(zeMemFree(ctx, ptr));
}

// Async device-to-device copy on the caller's queue (in order with torch's work on it).
int ds41_p2p_memcpy(void *queue, void *dst, const void *src, uint64_t n) {
    sycl::queue &q = *static_cast<sycl::queue *>(queue);
    q.memcpy(dst, src, n);
    return 0;
}

}  // extern "C"
