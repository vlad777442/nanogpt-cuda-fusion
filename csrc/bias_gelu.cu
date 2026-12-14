// Fused bias + exact (erf) GELU.
//
//   forward:  y  = gelu(h + b)                h: [M, N] (output of a bias-free matmul), b: [N]
//   backward: dz = dy * gelu'(h + b)          dh = dz,  db = sum_rows(dz)
//
// GELU is the exact form 0.5 * z * (1 + erf(z / sqrt(2))) (nn.GELU() default), computed in fp32
// (fp64 for fp64 inputs). Nothing extra is saved for backward: it recomputes z = h + b from the
// saved h and b.
//
// Kernels
//   bias_gelu_fwd       grid-stride elementwise, VEC-wide vector loads (16 B: 8 x bf16 / 4 x fp32)
//                       when N % VEC == 0 and pointers are aligned, else VEC = 1.
//   bias_gelu_bwd       2-D tiled: each thread owns VEC adjacent columns and walks a strided subset
//                       of rows, writing dh and accumulating db for its columns in registers. One
//                       fp32 partial row per row-group, summed by col_reduce. This removes the
//                       separate bias-gradient reduction that re-reads dz in eager PyTorch.
//   *_naive             baseline for ncu before/after: one scalar thread per element with an integer
//                       modulo for the column; backward writes dh then reduces db in a second kernel
//                       that re-reads dh from memory (the eager structure).
#include "common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace fused {

template <typename A>
__device__ __forceinline__ A gelu_f(A z) {
    return A(0.5) * z * (A(1) + erf(z * A(0.70710678118654752440)));
}
template <typename A>
__device__ __forceinline__ A gelu_grad(A z) {  // d/dz [0.5 z (1 + erf(z/sqrt2))]
    const A cdf = A(0.5) * (A(1) + erf(z * A(0.70710678118654752440)));
    const A pdf = exp(A(-0.5) * z * z) * A(0.39894228040143267794);  // 1/sqrt(2 pi)
    return cdf + z * pdf;
}

template <typename T, typename TB, int VEC>
__global__ void bias_gelu_fwd(const T* __restrict__ h, const TB* __restrict__ b, T* __restrict__ y,
                              int64_t M, int N) {
    using A = acc_t<T>;
    const int64_t nvec = M * (N / VEC);
    const int vec_per_row = N / VEC;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < nvec; i += (int64_t)gridDim.x * blockDim.x) {
        const int col = (int)(i % vec_per_row) * VEC;
        auto ph = load_pack<VEC>(h + i * VEC);
        Pack<T, VEC> po;
#pragma unroll
        for (int k = 0; k < VEC; ++k) po.v[k] = cvt<T>(gelu_f(cvt<A>(ph.v[k]) + cvt<A>(b[col + k])));
        store_pack<VEC>(y + i * VEC, po);
    }
}

template <typename T, typename TB, int VEC>
__global__ void bias_gelu_bwd(const T* __restrict__ dy, const T* __restrict__ h, const TB* __restrict__ b,
                              T* __restrict__ dh, acc_t<T>* __restrict__ db_part, int64_t M, int N) {
    using A = acc_t<T>;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (col >= N) return;
    A bv[VEC], acc[VEC];
#pragma unroll
    for (int k = 0; k < VEC; ++k) { bv[k] = cvt<A>(b[col + k]); acc[k] = 0; }
    for (int64_t r = blockIdx.y; r < M; r += gridDim.y) {
        const int64_t off = r * N + col;
        auto pd = load_pack<VEC>(dy + off);
        auto ph = load_pack<VEC>(h + off);
        Pack<T, VEC> po;
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            const A dz = cvt<A>(pd.v[k]) * gelu_grad(cvt<A>(ph.v[k]) + bv[k]);
            po.v[k] = cvt<T>(dz);
            acc[k] += dz;  // db from the unrounded fp32 dz
        }
        store_pack<VEC>(dh + off, po);
    }
#pragma unroll
    for (int k = 0; k < VEC; ++k) db_part[(int64_t)blockIdx.y * N + col + k] = acc[k];
}

// Sum G partial rows [G, N] -> [N]. Block = 32 columns x 8 row-groups.
template <typename A, typename TB>
__global__ void col_reduce(const A* __restrict__ part, int G, int N, TB* __restrict__ out) {
    __shared__ A s[8][33];
    const int c = blockIdx.x * 32 + threadIdx.x;
    A a = 0;
    if (c < N)
        for (int g = threadIdx.y; g < G; g += 8) a += part[(int64_t)g * N + c];
    s[threadIdx.y][threadIdx.x] = a;
    __syncthreads();
    if (threadIdx.y == 0 && c < N) {
        for (int i = 1; i < 8; ++i) a += s[i][threadIdx.x];
        out[c] = cvt<TB>(a);
    }
}

template <typename T, typename TB>
__global__ void bias_gelu_fwd_naive(const T* h, const TB* b, T* y, int64_t M, int N) {
    using A = acc_t<T>;
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < M * N) y[i] = cvt<T>(gelu_f(cvt<A>(h[i]) + cvt<A>(b[i % N])));
}

template <typename T, typename TB>
__global__ void bias_gelu_bwd_naive(const T* dy, const T* h, const TB* b, T* dh, int64_t M, int N) {
    using A = acc_t<T>;
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < M * N) dh[i] = cvt<T>(cvt<A>(dy[i]) * gelu_grad(cvt<A>(h[i]) + cvt<A>(b[i % N])));
}

template <typename T, typename TB>
__global__ void sum_rows_naive(const T* dh, int64_t M, int N, TB* db) {  // one thread per column
    using A = acc_t<T>;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;
    A a = 0;
    for (int64_t r = 0; r < M; ++r) a += cvt<A>(dh[r * N + c]);
    db[c] = cvt<TB>(a);
}

namespace {

template <typename F>
void dispatch_hb(at::ScalarType sh, at::ScalarType sb, F&& f) {
    if (sh == at::kDouble || sb == at::kDouble) {
        TORCH_CHECK(sh == at::kDouble && sb == at::kDouble, "bias_gelu: float64 only when h and b are both float64");
        f(double{}, double{});
        return;
    }
    dispatch_f32_bf16(sh, "h", [&](auto th) { dispatch_f32_bf16(sb, "bias", [&](auto tb) { f(th, tb); }); });
}

template <typename T>
constexpr int vec_for() { return 16 / sizeof(T) >= 1 ? 16 / (int)sizeof(T) : 1; }

int64_t grid_for(int64_t work, int threads, int sms) {
    return std::max<int64_t>(1, std::min<int64_t>((work + threads - 1) / threads, (int64_t)sms * 32));
}

}  // namespace

// impl: 0 = optimized (vectorized when possible), 1 = scalar (VEC = 1) optimized structure, 2 = naive
at::Tensor bias_gelu_fwd_op(const at::Tensor& h, const at::Tensor& b, int64_t impl) {
    check_cuda_contig(h, "h");
    check_cuda_contig(b, "bias");
    TORCH_CHECK(h.dim() >= 1 && b.dim() == 1 && b.size(0) == h.size(-1), "bias must be [N] with N = h.size(-1)");
    TORCH_CHECK(h.get_device() == b.get_device(), "h and bias on different devices");
    auto y = at::empty_like(h);
    const int N = h.size(-1);
    const int64_t M = N > 0 ? h.numel() / N : 0;
    if (M == 0 || N == 0) return y;
    const at::cuda::CUDAGuard guard(h.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    dispatch_hb(h.scalar_type(), b.scalar_type(), [&](auto th, auto tb) {
        using T = decltype(th); using TB = decltype(tb);
        const T* ph = reinterpret_cast<const T*>(h.data_ptr());
        const TB* pb = reinterpret_cast<const TB*>(b.data_ptr());
        T* py = reinterpret_cast<T*>(y.data_ptr());
        constexpr int V = vec_for<T>();
        const int threads = 256;
        if (impl == 2) {
            bias_gelu_fwd_naive<T, TB><<<(M * N + threads - 1) / threads, threads, 0, stream>>>(ph, pb, py, M, N);
        } else if (impl == 0 && N % V == 0 && aligned(ph, 16) && aligned(py, 16)) {
            bias_gelu_fwd<T, TB, V><<<grid_for(M * N / V, threads, sms), threads, 0, stream>>>(ph, pb, py, M, N);
        } else {
            bias_gelu_fwd<T, TB, 1><<<grid_for(M * N, threads, sms), threads, 0, stream>>>(ph, pb, py, M, N);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return y;
}

// Returns {dh, db}.
std::vector<at::Tensor> bias_gelu_bwd_op(const at::Tensor& dy, const at::Tensor& h, const at::Tensor& b, int64_t impl) {
    check_cuda_contig(dy, "dy");
    check_cuda_contig(h, "h");
    check_cuda_contig(b, "bias");
    TORCH_CHECK(dy.sizes() == h.sizes() && dy.scalar_type() == h.scalar_type(), "dy must match h");
    auto dh = at::empty_like(h);
    auto db = at::empty_like(b);
    const int N = h.size(-1);
    const int64_t M = N > 0 ? h.numel() / N : 0;
    if (M == 0 || N == 0) { db.zero_(); return {dh, db}; }
    const at::cuda::CUDAGuard guard(h.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    dispatch_hb(h.scalar_type(), b.scalar_type(), [&](auto th, auto tb) {
        using T = decltype(th); using TB = decltype(tb); using A = acc_t<T>;
        const T* pdy = reinterpret_cast<const T*>(dy.data_ptr());
        const T* ph = reinterpret_cast<const T*>(h.data_ptr());
        const TB* pb = reinterpret_cast<const TB*>(b.data_ptr());
        T* pdh = reinterpret_cast<T*>(dh.data_ptr());
        TB* pdb = reinterpret_cast<TB*>(db.data_ptr());
        if (impl == 2) {
            const int threads = 256;
            bias_gelu_bwd_naive<T, TB><<<(M * N + threads - 1) / threads, threads, 0, stream>>>(pdy, ph, pb, pdh, M, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            sum_rows_naive<T, TB><<<(N + threads - 1) / threads, threads, 0, stream>>>(pdh, M, N, pdb);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        constexpr int V = vec_for<T>();
        const bool vec_ok = impl == 0 && N % V == 0 && aligned(pdy, 16) && aligned(ph, 16) && aligned(pdh, 16);
        auto launch = [&](auto vtag) {
            constexpr int VV = decltype(vtag)::value;
            const int threads = 128;
            const int col_threads = (N / VV + threads - 1) / threads;  // blocks along columns
            // row-groups: fill the GPU (~8 blocks/SM), but keep >= 16 rows per group so the
            // partial-row traffic stays small next to the main [M, N] traffic.
            int64_t G = std::max<int64_t>(1, (int64_t)sms * 8 / col_threads);
            G = std::min<int64_t>(G, std::max<int64_t>(1, M / 16));
            G = std::min<int64_t>(G, 65535);
            auto part = at::empty({G, N}, h.options().dtype(sizeof(A) == 8 ? at::kDouble : at::kFloat));
            A* pp = reinterpret_cast<A*>(part.data_ptr());
            bias_gelu_bwd<T, TB, VV><<<dim3(col_threads, G), threads, 0, stream>>>(pdy, ph, pb, pdh, pp, M, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            col_reduce<A, TB><<<(N + 31) / 32, dim3(32, 8), 0, stream>>>(pp, (int)G, N, pdb);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        if (vec_ok) launch(std::integral_constant<int, V>{});
        else launch(std::integral_constant<int, 1>{});
    });
    return {dh, db};
}

}  // namespace fused
