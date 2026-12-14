#pragma once
// Shared helpers for the fused kernels: dtype conversion, vector packs, warp reductions,
// dtype dispatch.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace fused {

// Accumulation type: fp32 for fp32/bf16 inputs, fp64 for fp64 (gradcheck).
template <typename T> struct Acc { using type = float; };
template <> struct Acc<double> { using type = double; };
template <typename T> using acc_t = typename Acc<T>::type;

template <typename To, typename From>
__device__ __forceinline__ To cvt(From v) { return static_cast<To>(v); }
template <> __device__ __forceinline__ float cvt<float, __nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ double cvt<double, __nv_bfloat16>(__nv_bfloat16 v) { return (double)__bfloat162float(v); }
template <> __device__ __forceinline__ __nv_bfloat16 cvt<__nv_bfloat16, float>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 cvt<__nv_bfloat16, double>(double v) { return __double2bfloat16(v); }
template <> __device__ __forceinline__ __nv_bfloat16 cvt<__nv_bfloat16, __nv_bfloat16>(__nv_bfloat16 v) { return v; }

// N contiguous elements loaded/stored as one aligned vector access
// (float x4 -> 16 B, bf16 x4 -> 8 B, bf16 x8 -> 16 B).
template <typename T, int N>
struct alignas(sizeof(T) * N) Pack { T v[N]; };

template <int N, typename T>
__device__ __forceinline__ Pack<T, N> load_pack(const T* p) { return *reinterpret_cast<const Pack<T, N>*>(p); }
template <int N, typename T>
__device__ __forceinline__ void store_pack(T* p, const Pack<T, N>& v) { *reinterpret_cast<Pack<T, N>*>(p) = v; }

template <typename A>
__device__ __forceinline__ A warp_sum(A v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float acc_rsqrt(float v) { return rsqrtf(v); }
__device__ __forceinline__ double acc_rsqrt(double v) { return 1.0 / sqrt(v); }

// Product rounded to the accumulation type, never contracted into an FMA. Used where the same
// product is formed in two passes and must agree exactly (e.g. LayerNorm backward g = dy * w:
// a contracted first pass and a rounded second pass leave g - mean(g) != 0, which rstd = 1/sqrt(eps)
// amplifies for zero-variance rows).
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double mul_rn(double a, double b) { return __dmul_rn(a, b); }

inline bool aligned(const void* p, size_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; }

// Calls f(T{}) with T the C++ type for a float32 / bfloat16 tensor dtype.
template <typename F>
void dispatch_f32_bf16(at::ScalarType t, const char* what, F&& f) {
    switch (t) {
        case at::kFloat: f(float{}); break;
        case at::kBFloat16: f(__nv_bfloat16{}); break;
        default: TORCH_CHECK(false, what, ": dtype must be float32 or bfloat16 (or all float64), got ", t);
    }
}

inline void check_cuda_contig(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    auto s = t.scalar_type();
    TORCH_CHECK(s == at::kFloat || s == at::kBFloat16 || s == at::kDouble,
                name, ": dtype must be float32, bfloat16 or float64, got ", s);
}

}  // namespace fused
