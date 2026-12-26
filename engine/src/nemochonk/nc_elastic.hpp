// engine/src/nemochonk/nc_elastic.hpp - Per-GPU CUDA Virtual Memory Management (VMM) for Elastic VRAM (--elastic).
// Reserves fixed virtual address ranges for DSA KV caches and MoE expert pools on each GPU,
// dynamically borrowing physical chunks (nc_vmm_chunk_bytes) from the end of the expert range as context grows - the top
// slots of every layer when the pool is interleaved - and returning them on reset_state().
#pragma once

#if !defined(STRATA_USE_HIP)
#include <cuda.h>
#endif
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::nemochonk {

#if defined(STRATA_USE_HIP)
// HIP (ROCm 6+, Linux and Windows): the same elastic ranges through hipMemAddressReserve / hipMemCreate / hipMemMap /
// hipMemSetAccess, as the main engine's src/core/vmm.cpp does.  Only where the device reports virtual memory management
// support; STRATA_HIP_VMM=0 turns it off (then --elastic finds granularity 0 and stays off, as on a CUDA driver without VMM).
inline bool nc_vmm_api_ok() {
    static const bool ok = [] {
        const char* off = std::getenv("STRATA_HIP_VMM");
        return !(off && std::strcmp(off, "0") == 0);
    }();
    return ok;
}

inline hipMemAllocationProp nc_vmm_prop(int dev_id) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev_id;
    return p;
}

inline uint64_t nc_vmm_granularity(int dev_id) {
    if (!nc_vmm_api_ok()) return 0;
    int vmm = 0;
    if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev_id) != hipSuccess || !vmm) {
        (void)hipGetLastError();
        return 0;
    }
    const hipMemAllocationProp prop = nc_vmm_prop(dev_id);
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
        (void)hipGetLastError();
        return 0;
    }
    return (uint64_t)g;
}

inline uint64_t nc_vmm_chunk_new(int dev_id, uint64_t gran) {
    if (!nc_vmm_api_ok() || gran == 0) return 0;
    const hipMemAllocationProp prop = nc_vmm_prop(dev_id);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (hipMemCreate(&h, (size_t)gran, &prop, 0) != hipSuccess) { (void)hipGetLastError(); return 0; }
    return (uint64_t)(uintptr_t)h;
}

inline void nc_vmm_chunk_free(uint64_t h) {
    if (h != 0 && nc_vmm_api_ok()) (void)hipMemRelease((hipMemGenericAllocationHandle_t)(uintptr_t)h);
}

inline bool nc_vmm_va_reserve(uint64_t* base, uint64_t bytes) {
    void* p = nullptr;
    if (hipMemAddressReserve(&p, (size_t)bytes, 0, nullptr, 0) != hipSuccess) { (void)hipGetLastError(); return false; }
    *base = (uint64_t)(uintptr_t)p;
    return true;
}
inline void nc_vmm_va_free(uint64_t base, uint64_t bytes) { (void)hipMemAddressFree((void*)(uintptr_t)base, (size_t)bytes); }
inline bool nc_vmm_map(uint64_t at, uint64_t bytes, uint64_t h) {
    if (hipMemMap((void*)(uintptr_t)at, (size_t)bytes, 0, (hipMemGenericAllocationHandle_t)(uintptr_t)h, 0) == hipSuccess) return true;
    (void)hipGetLastError();
    return false;
}
inline bool nc_vmm_unmap(uint64_t at, uint64_t bytes) {
    if (hipMemUnmap((void*)(uintptr_t)at, (size_t)bytes) == hipSuccess) return true;
    (void)hipGetLastError();
    return false;
}
inline bool nc_vmm_set_access(int dev_id, uint64_t at, uint64_t bytes) {
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = dev_id;
    d.flags = hipMemAccessFlagsProtReadWrite;
    if (hipMemSetAccess((void*)(uintptr_t)at, (size_t)bytes, &d, 1) == hipSuccess) return true;
    (void)hipGetLastError();
    return false;
}
#else

struct NcVmmApi {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const NcVmmApi& get() {
        static NcVmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (!resolve("cuDeviceGetAttribute", a.dev_attr) ||
                !resolve("cuMemGetAllocationGranularity", a.get_gran) ||
                !resolve("cuMemAddressReserve", a.reserve) ||
                !resolve("cuMemAddressFree", a.free_va) ||
                !resolve("cuMemCreate", a.create) ||
                !resolve("cuMemRelease", a.release) ||
                !resolve("cuMemMap", a.map) ||
                !resolve("cuMemUnmap", a.unmap) ||
                !resolve("cuMemSetAccess", a.access)) {
                return;
            }
            a.ok = true;
        });
        return a;
    }
};

inline uint64_t nc_vmm_granularity(int dev_id) {
    const auto& a = NcVmmApi::get();
    if (!a.ok) return 0;
    int vmm = 0;
    if (a.dev_attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice)dev_id) != CUDA_SUCCESS || !vmm)
        return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    size_t g = 0;
    if (a.get_gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return 0;
    return (uint64_t)g;
}

inline uint64_t nc_vmm_chunk_new(int dev_id, uint64_t gran) {
    const auto& a = NcVmmApi::get();
    if (!a.ok || gran == 0) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t)gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (uint64_t)h;
}

inline void nc_vmm_chunk_free(uint64_t h) {
    if (h != 0 && NcVmmApi::get().ok) {
        NcVmmApi::get().release((CUmemGenericAllocationHandle)h);
    }
}

inline bool nc_vmm_va_reserve(uint64_t* base, uint64_t bytes) {
    CUdeviceptr p = 0;
    if (NcVmmApi::get().reserve(&p, (size_t)bytes, 0, 0, 0) != CUDA_SUCCESS) return false;
    *base = (uint64_t)p;
    return true;
}
inline void nc_vmm_va_free(uint64_t base, uint64_t bytes) { NcVmmApi::get().free_va((CUdeviceptr)base, (size_t)bytes); }
inline bool nc_vmm_map(uint64_t at, uint64_t bytes, uint64_t h) {
    return NcVmmApi::get().map((CUdeviceptr)at, (size_t)bytes, 0, (CUmemGenericAllocationHandle)h, 0) == CUDA_SUCCESS;
}
inline bool nc_vmm_unmap(uint64_t at, uint64_t bytes) { return NcVmmApi::get().unmap((CUdeviceptr)at, (size_t)bytes) == CUDA_SUCCESS; }
inline bool nc_vmm_set_access(int dev_id, uint64_t at, uint64_t bytes) {
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = dev_id;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return NcVmmApi::get().access((CUdeviceptr)at, (size_t)bytes, &d, 1) == CUDA_SUCCESS;
}
inline bool nc_vmm_api_ok() { return NcVmmApi::get().ok; }
#endif  // STRATA_USE_HIP

// The chunk an elastic range maps at a time: the driver's minimum granularity is 64 KiB-ish on Windows HIP, which made the
// 19 GiB expert pool ~300K chunks - minutes of hipMemMap at load and hours of hipMemUnmap at unload (2026-12-19, R9700).
// 2 MiB (rounded up to the granularity; NC_VMM_CHUNK_MB overrides) keeps the 27 KV ranges' first chunks small.
inline uint64_t nc_vmm_chunk_bytes(int dev_id) {
    const uint64_t g = nc_vmm_granularity(dev_id);
    if (g == 0) return 0;
    uint64_t want = 2ull << 20;
    if (const char* e = std::getenv("NC_VMM_CHUNK_MB")) {
        const long mb = std::strtol(e, nullptr, 10);
        if (mb > 0) want = (uint64_t)mb << 20;
    }
    return ((want + g - 1) / g) * g;
}

// The slots of one layer that lie wholly inside the first mapped_b bytes of an interleaved expert pool: slot s is at s * row + off.
inline int nc_elastic_slots(uint64_t mapped_b, uint64_t off, uint64_t expert_b, uint64_t row, int max_slots) {
    if (row == 0 || expert_b == 0 || mapped_b < off + expert_b) return 0;
    const uint64_t n = (mapped_b - off - expert_b) / row + 1;
    return n < (uint64_t)max_slots ? (int)n : max_slots;
}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() { release(); }
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&& o) noexcept
        : dev_id_(o.dev_id_), gran_(o.gran_), base_(o.base_), h_(std::move(o.h_)) {
        o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
    }
    NcVmmRange& operator=(NcVmmRange&& o) noexcept {
        if (this != &o) {
            release();
            dev_id_ = o.dev_id_; gran_ = o.gran_; base_ = o.base_; h_ = std::move(o.h_);
            o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
        }
        return *this;
    }

    bool reserve(int dev_id, uint64_t bytes) {
        release();
        const uint64_t g = nc_vmm_chunk_bytes(dev_id);
        if (!nc_vmm_api_ok() || g == 0 || bytes == 0) return false;
        const uint64_t n = (bytes + g - 1) / g;
        uint64_t p = 0;
        if (!nc_vmm_va_reserve(&p, n * g)) return false;
        dev_id_ = dev_id;
        gran_ = g;
        base_ = p;
        h_.assign((size_t)n, 0);
        return true;
    }

    void release() {
        if (base_ == 0) return;
        for (int64_t i = 0; i < chunks(); ++i) nc_vmm_chunk_free(unmap(i));
        nc_vmm_va_free(base_, (uint64_t)h_.size() * gran_);
        base_ = 0;
        gran_ = 0;
        dev_id_ = -1;
        h_.clear();
    }

    uint8_t* base() const { return reinterpret_cast<uint8_t*>((uintptr_t)base_); }
    uint64_t granularity() const { return gran_; }
    int64_t chunks() const { return (int64_t)h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(size_t)i] != 0; }

    int64_t mapped_prefix() const {
        int64_t n = 0;
        while (n < chunks() && h_[(size_t)n] != 0) ++n;
        return n;
    }

    uint64_t mapped_bytes() const { return (uint64_t)mapped_prefix() * gran_; }

    uint64_t unmap(int64_t i) {
        if (!mapped(i)) return 0;
        const uint64_t h = h_[(size_t)i];
        if (!nc_vmm_unmap(base_ + (uint64_t)i * gran_, gran_)) return 0;
        h_[(size_t)i] = 0;
        return h;
    }

    template <class TakeFn>
    bool map_range(int64_t lo, int64_t hi, TakeFn&& take) {
        lo = lo < 0 ? 0 : lo;
        hi = hi > chunks() ? chunks() : hi;
        int64_t run = -1;
        for (int64_t i = lo; i < hi; ++i) {
            if (mapped(i)) {
                if (run >= 0 && !commit_run(run, i)) return false;
                run = -1;
                continue;
            }
            uint64_t h = take();
            if (h == 0) h = nc_vmm_chunk_new(dev_id_, gran_);
            if (h == 0 || !map_one(i, h)) {
                if (h != 0) nc_vmm_chunk_free(h);
                if (run >= 0) commit_run(run, i);
                return false;
            }
            if (run < 0) run = i;
        }
        return run < 0 || commit_run(run, hi);
    }

private:
    bool map_one(int64_t i, uint64_t h) {
        if (!nc_vmm_map(base_ + (uint64_t)i * gran_, gran_, h)) return false;
        h_[(size_t)i] = h;
        return true;
    }

    bool commit_run(int64_t lo, int64_t hi) {
        if (hi <= lo) return true;
        if (nc_vmm_set_access(dev_id_, base_ + (uint64_t)lo * gran_, (uint64_t)(hi - lo) * gran_)) return true;
        for (int64_t c = lo; c < hi; ++c) nc_vmm_chunk_free(unmap(c));
        return false;
    }

    int dev_id_ = -1;
    uint64_t gran_ = 0;
    uint64_t base_ = 0;
    std::vector<uint64_t> h_;
};

}  // namespace strata::nemochonk
