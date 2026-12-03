#pragma once

// Simplified API for asynchronous data loading.

#include "common.cuh"


static __device__ __forceinline__ unsigned int ggml_cuda_cvta_generic_to_shared(void * generic_ptr) {
#ifdef CP_ASYNC_AVAILABLE
    return __cvta_generic_to_shared(generic_ptr);
#else
    GGML_UNUSED(generic_ptr);
    NO_DEVICE_CODE;
    return 0;
#endif // CP_ASYNC_AVAILABLE
}

// Copies data from global to shared memory, cg == cache global.
// Both the src and dst pointers must be aligned to 16 bit.
// Shared memory uses 32 bit addressing, the pointer is passed as unsigned int.
// Generic pointers can be converted to 32 bit shared memory pointers using __cvta_generic_to_shared.
// Only the 16 bit copy is exposed because 4 and 8 bit copies did not yield performance improvements.
template <int preload>
static __device__ __forceinline__ void cp_async_cg_16(const unsigned int dst, const void * src) {
    static_assert(preload == 0 || preload == 64 || preload == 128 || preload == 256, "bad preload");
#ifdef CP_ASYNC_AVAILABLE
#if CUDART_VERSION >= 11040
    if (preload == 256) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
            : : "r"(dst), "l"(src));
    } else if (preload == 128) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
            : : "r"(dst), "l"(src));
    } else if (preload == 64) {
        asm volatile("cp.async.cg.shared.global.L2::64B [%0], [%1], 16;"
            : : "r"(dst), "l"(src));
    } else
#endif // CUDART_VERSION >= 11040
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            : : "r"(dst), "l"(src));
    }
#else
    GGML_UNUSED(dst);
    GGML_UNUSED(src);
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

// Makes each thread wait until its asynchronous data copies are done.
// This does NOT provide any additional synchronization.
// In particular, when copying data with multiple warps a call to __syncthreads will be needed.
static __device__ __forceinline__ void cp_async_wait_all() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_all;");
#else
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

// Commits the copies issued since the last commit as one group.
static __device__ __forceinline__ void cp_async_commit_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;");
#else
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

// Makes each thread wait until at most n of its copy groups are pending.
// Like cp_async_wait_all, this does NOT provide any additional synchronization.
template <int n>
static __device__ __forceinline__ void cp_async_wait_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" : : "n"(n));
#else
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

#if defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(GCN5)
#define GCN_GLOBAL_TO_LDS_AVAILABLE

// The instruction offset advances both the global address and the LDS address.
// Adjust the scalar global base for each row so that M0 can be shared by the group.
#define GGML_GCN_LDS_ROW(r) \
    "global_load_dword %[lane], %[src" #r "] offset:(%[stride]*" #r ") lds\n\t" \
    ".if %[words] == 128\n\t" \
    "global_load_dword %[lane], %[src" #r "] offset:(%[stride]*" #r "+256) lds\n\t" \
    ".endif\n\t"
#define GGML_GCN_LDS_SRC(r) [src##r] "s"(addr + uint64_t(r*delta))

template <int row_words, int stride_tile, int group_rows>
static __device__ __forceinline__ void cp_async_global_to_lds_group(const half2 * src, half2 * dst, const int stride_src, const int lane) {
    static_assert(row_words == 64 || row_words == 128, "bad row size");
    static_assert(group_rows == 4 || group_rows == 8, "bad row group");
    static_assert((group_rows - 1)*stride_tile*4 + (row_words - 64)*4 <= 4095, "bad DMA offset");
    const uint64_t ptr = reinterpret_cast<uintptr_t>(src);
    const uint64_t addr = uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(ptr)))) |
                         (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(ptr >> 32)))) << 32);
    const int64_t delta = (int64_t(stride_src) - stride_tile)*4;
    const uint32_t lds = __builtin_amdgcn_readfirstlane(uint32_t(reinterpret_cast<uintptr_t>(dst)));
    uint32_t saved_m0;
    if constexpr (group_rows == 8) {
        asm volatile("s_mov_b32 %[save], m0\n\ts_mov_b32 m0, %[dst]\n\ts_nop 0\n\t"
            GGML_GCN_LDS_ROW(0) GGML_GCN_LDS_ROW(1) GGML_GCN_LDS_ROW(2) GGML_GCN_LDS_ROW(3)
            GGML_GCN_LDS_ROW(4) GGML_GCN_LDS_ROW(5) GGML_GCN_LDS_ROW(6) GGML_GCN_LDS_ROW(7)
            "s_mov_b32 m0, %[save]"
            : [save] "=&s"(saved_m0) : [dst] "s"(lds), [lane] "v"(lane*4), [stride] "n"(stride_tile*4), [words] "n"(row_words),
              GGML_GCN_LDS_SRC(0), GGML_GCN_LDS_SRC(1), GGML_GCN_LDS_SRC(2), GGML_GCN_LDS_SRC(3),
              GGML_GCN_LDS_SRC(4), GGML_GCN_LDS_SRC(5), GGML_GCN_LDS_SRC(6), GGML_GCN_LDS_SRC(7) : "memory");
    } else {
        asm volatile("s_mov_b32 %[save], m0\n\ts_mov_b32 m0, %[dst]\n\ts_nop 0\n\t"
            GGML_GCN_LDS_ROW(0) GGML_GCN_LDS_ROW(1) GGML_GCN_LDS_ROW(2) GGML_GCN_LDS_ROW(3)
            "s_mov_b32 m0, %[save]"
            : [save] "=&s"(saved_m0) : [dst] "s"(lds), [lane] "v"(lane*4), [stride] "n"(stride_tile*4), [words] "n"(row_words),
              GGML_GCN_LDS_SRC(0), GGML_GCN_LDS_SRC(1), GGML_GCN_LDS_SRC(2), GGML_GCN_LDS_SRC(3) : "memory");
    }
}
#undef GGML_GCN_LDS_SRC
#undef GGML_GCN_LDS_ROW

// This does not synchronize different waves in the workgroup.
static __device__ __forceinline__ void cp_async_global_to_lds_wait_all() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}
#endif // GGML_USE_HIP && __HIP_DEVICE_COMPILE__ && GCN5
