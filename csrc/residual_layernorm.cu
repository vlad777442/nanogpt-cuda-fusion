// Fused residual-add + LayerNorm.
//
//   forward:  x_out = x + h                      (stored in x's dtype)
//             y     = (x_out - mean) * rstd * w + b   (stored in y_dtype)
//             mean, rstd saved (fp32; fp64 for fp64 inputs)
//   backward: given dy (grad of y) and gx (grad of x_out, optional)
//             d     = gx + LN_backward(dy)            (grad of x and of h)
//             dw    = sum_rows(dy * xhat), db = sum_rows(dy)
//
// Statistics: two-pass (mean, then sum of squared deviations) over the row, which is held in
// registers by the optimized path, so the second pass costs no memory traffic. Variance is the
// biased (population) variance, as in torch.nn.LayerNorm. LN is applied to x_out *after* rounding
// to x's dtype, which is what eager `x = x + h; ln(x)` does.
//
// Kernels
//   *_reg      one warp per row, row cached in registers, 4-wide vector loads.
//              Requires C % 4 == 0, 4-element-aligned pointers, C <= 1024 (CHUNKS <= 8).
//   *_generic  one warp per row, scalar loads, re-reads its own row from global memory.
//              Any C, any alignment (awkward shapes, large rows).
//   *_naive    deliberately naive baseline for ncu before/after: one block per row, scalar loads,
//              shared-memory tree reductions, x + h recomputed from global memory in every pass.
//
// Backward dw/db: the _reg kernel is persistent (grid-stride over rows); each lane accumulates the
// dw/db contributions of its columns in registers, the block reduces its warps in shared memory and
// writes one partial row; ln_col_reduce sums the partial rows. The generic/naive paths compute
// dw/db with a separate column kernel that re-reads dy and x_out.
#include "common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <tuple>

namespace fused {

constexpr int kWarps = 4;  // warps (rows in flight) per block in the warp-per-row kernels
constexpr int kVec = 4;

// --------------------------------------------------------------------------------------------
// forward
// --------------------------------------------------------------------------------------------
template <typename TX, typename TH, typename TY, typename TW, int CHUNKS>
__global__ void __launch_bounds__(kWarps * 32)
residual_ln_fwd_reg(const TX* __restrict__ x, const TH* __restrict__ h, const TW* __restrict__ w,
                    const TW* __restrict__ b, TX* __restrict__ xo, TY* __restrict__ y,
                    acc_t<TX>* __restrict__ mean, acc_t<TX>* __restrict__ rstd, int M, int C,
                    acc_t<TX> eps) {
    using A = acc_t<TX>;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row >= M) return;
    const size_t off = (size_t)row * C;

    A v[CHUNKS][kVec];
    A sum = 0;
#pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
        const int col = (j * 32 + lane) * kVec;
        if (col < C) {
            auto px = load_pack<kVec>(x + off + col);
            auto ph = load_pack<kVec>(h + off + col);
            Pack<TX, kVec> po;
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
                po.v[k] = cvt<TX>(cvt<A>(px.v[k]) + cvt<A>(ph.v[k]));
                v[j][k] = cvt<A>(po.v[k]);  // LN sees the rounded residual, like eager
                sum += v[j][k];
            }
            store_pack<kVec>(xo + off + col, po);
        }
    }
    const A mu = warp_sum(sum) / C;
    A sq = 0;
#pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
        if ((j * 32 + lane) * kVec < C) {
#pragma unroll
            for (int k = 0; k < kVec; ++k) { const A d = v[j][k] - mu; sq += d * d; }
        }
    }
    const A rs = acc_rsqrt(warp_sum(sq) / C + eps);
    if (lane == 0) { mean[row] = mu; rstd[row] = rs; }
#pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
        const int col = (j * 32 + lane) * kVec;
        if (col < C) {
            auto pw = load_pack<kVec>(w + col);
            Pack<TY, kVec> py;
            if (b != nullptr) {
                auto pb = load_pack<kVec>(b + col);
#pragma unroll
                for (int k = 0; k < kVec; ++k)
                    py.v[k] = cvt<TY>((v[j][k] - mu) * rs * cvt<A>(pw.v[k]) + cvt<A>(pb.v[k]));
            } else {
#pragma unroll
                for (int k = 0; k < kVec; ++k) py.v[k] = cvt<TY>((v[j][k] - mu) * rs * cvt<A>(pw.v[k]));
            }
            store_pack<kVec>(y + off + col, py);
        }
    }
}

template <typename TX, typename TH, typename TY, typename TW>
__global__ void __launch_bounds__(kWarps * 32)
residual_ln_fwd_generic(const TX* __restrict__ x, const TH* __restrict__ h, const TW* __restrict__ w,
                        const TW* __restrict__ b, TX* __restrict__ xo, TY* __restrict__ y,
                        acc_t<TX>* __restrict__ mean, acc_t<TX>* __restrict__ rstd, int M, int C,
                        acc_t<TX> eps) {
    using A = acc_t<TX>;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row >= M) return;
    const size_t off = (size_t)row * C;
    A sum = 0;
    for (int c = lane; c < C; c += 32) {
        const TX s = cvt<TX>(cvt<A>(x[off + c]) + cvt<A>(h[off + c]));
        xo[off + c] = s;
        sum += cvt<A>(s);
    }
    const A mu = warp_sum(sum) / C;
    A sq = 0;
    for (int c = lane; c < C; c += 32) { const A d = cvt<A>(xo[off + c]) - mu; sq += d * d; }  // own writes
    const A rs = acc_rsqrt(warp_sum(sq) / C + eps);
    if (lane == 0) { mean[row] = mu; rstd[row] = rs; }
    for (int c = lane; c < C; c += 32) {
        A o = (cvt<A>(xo[off + c]) - mu) * rs * cvt<A>(w[c]);
        if (b != nullptr) o += cvt<A>(b[c]);
        y[off + c] = cvt<TY>(o);
    }
}

template <typename A>
__device__ A block_sum_naive(A v, A* smem) {  // blockDim.x must be a power of two
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const A r = smem[0];
    __syncthreads();
    return r;
}

template <typename TX, typename TH, typename TY, typename TW>
__global__ void residual_ln_fwd_naive(const TX* x, const TH* h, const TW* w, const TW* b, TX* xo, TY* y,
                                      acc_t<TX>* mean, acc_t<TX>* rstd, int M, int C, acc_t<TX> eps) {
    using A = acc_t<TX>;
    extern __shared__ unsigned char smem_raw[];
    A* smem = reinterpret_cast<A*>(smem_raw);
    const int row = blockIdx.x;
    const size_t off = (size_t)row * C;
    A s = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) s += cvt<A>(cvt<TX>(cvt<A>(x[off + c]) + cvt<A>(h[off + c])));
    const A mu = block_sum_naive(s, smem) / C;
    A q = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const A d = cvt<A>(cvt<TX>(cvt<A>(x[off + c]) + cvt<A>(h[off + c]))) - mu;
        q += d * d;
    }
    const A rs = acc_rsqrt(block_sum_naive(q, smem) / C + eps);
    if (threadIdx.x == 0) { mean[row] = mu; rstd[row] = rs; }
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const TX sx = cvt<TX>(cvt<A>(x[off + c]) + cvt<A>(h[off + c]));
        xo[off + c] = sx;
        A o = (cvt<A>(sx) - mu) * rs * cvt<A>(w[c]);
        if (b != nullptr) o += cvt<A>(b[c]);
        y[off + c] = cvt<TY>(o);
    }
}

// --------------------------------------------------------------------------------------------
// backward
// --------------------------------------------------------------------------------------------
template <typename TX, typename TH, typename TY, typename TW, int CHUNKS>
__global__ void __launch_bounds__(kWarps * 32)
residual_ln_bwd_reg(const TY* __restrict__ dy, const TX* __restrict__ gx, const TX* __restrict__ xo,
                    const acc_t<TX>* __restrict__ mean, const acc_t<TX>* __restrict__ rstd,
                    const TW* __restrict__ w, TX* __restrict__ dx, TH* __restrict__ dh,
                    acc_t<TX>* __restrict__ dw_part, acc_t<TX>* __restrict__ db_part, int M, int C) {
    using A = acc_t<TX>;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    A wr[CHUNKS][kVec], dwa[CHUNKS][kVec], dba[CHUNKS][kVec];
#pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
        const int col = (j * 32 + lane) * kVec;
        Pack<TW, kVec> pw;
        if (col < C) pw = load_pack<kVec>(w + col);
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            wr[j][k] = col < C ? cvt<A>(pw.v[k]) : A(0);
            dwa[j][k] = 0; dba[j][k] = 0;
        }
    }
    for (int row = blockIdx.x * kWarps + warp; row < M; row += gridDim.x * kWarps) {
        const size_t off = (size_t)row * C;
        const A mu = mean[row], rs = rstd[row];
        A xh[CHUNKS][kVec], g[CHUNKS][kVec];
        A s1 = 0, s2 = 0;
#pragma unroll
        for (int j = 0; j < CHUNKS; ++j) {
            const int col = (j * 32 + lane) * kVec;
            if (col < C) {
                auto px = load_pack<kVec>(xo + off + col);
                auto pd = load_pack<kVec>(dy + off + col);
#pragma unroll
                for (int k = 0; k < kVec; ++k) {
                    const A d = cvt<A>(pd.v[k]);
                    xh[j][k] = (cvt<A>(px.v[k]) - mu) * rs;
                    g[j][k] = mul_rn(d, wr[j][k]);
                    s1 += g[j][k];
                    s2 += g[j][k] * xh[j][k];
                    dwa[j][k] += d * xh[j][k];
                    dba[j][k] += d;
                }
            }
        }
        s1 = warp_sum(s1) / C;
        s2 = warp_sum(s2) / C;
#pragma unroll
        for (int j = 0; j < CHUNKS; ++j) {
            const int col = (j * 32 + lane) * kVec;
            if (col < C) {
                A r[kVec];
#pragma unroll
                for (int k = 0; k < kVec; ++k) r[k] = rs * (g[j][k] - s1 - xh[j][k] * s2);
                if (gx != nullptr) {
                    auto pg = load_pack<kVec>(gx + off + col);
#pragma unroll
                    for (int k = 0; k < kVec; ++k) r[k] += cvt<A>(pg.v[k]);
                }
                Pack<TX, kVec> pdx;
#pragma unroll
                for (int k = 0; k < kVec; ++k) pdx.v[k] = cvt<TX>(r[k]);
                store_pack<kVec>(dx + off + col, pdx);
                if (dh != nullptr) {
                    Pack<TH, kVec> pdh;
#pragma unroll
                    for (int k = 0; k < kVec; ++k) pdh.v[k] = cvt<TH>(r[k]);
                    store_pack<kVec>(dh + off + col, pdh);
                }
            }
        }
    }
    // block-level reduction of the per-lane dw/db partials -> one partial row per block
    extern __shared__ unsigned char smem_raw[];
    A* sdw = reinterpret_cast<A*>(smem_raw);
    A* sdb = sdw + kWarps * C;
#pragma unroll
    for (int j = 0; j < CHUNKS; ++j) {
        const int col = (j * 32 + lane) * kVec;
        if (col < C) {
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
                sdw[warp * C + col + k] = dwa[j][k];
                sdb[warp * C + col + k] = dba[j][k];
            }
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        A a = 0, bb = 0;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) { a += sdw[i * C + c]; bb += sdb[i * C + c]; }
        dw_part[(size_t)blockIdx.x * C + c] = a;
        if (db_part != nullptr) db_part[(size_t)blockIdx.x * C + c] = bb;
    }
}

// Sum G partial rows [G, C] -> [C]. Block = 32 columns x 8 row-groups.
template <typename A, typename TW>
__global__ void ln_col_reduce(const A* __restrict__ dw_part, const A* __restrict__ db_part, int G, int C,
                              TW* __restrict__ dw, TW* __restrict__ db) {
    __shared__ A s[2][8][33];
    const int c = blockIdx.x * 32 + threadIdx.x;
    A a = 0, bb = 0;
    if (c < C) {
        for (int g = threadIdx.y; g < G; g += 8) {
            a += dw_part[(size_t)g * C + c];
            if (db_part != nullptr) bb += db_part[(size_t)g * C + c];
        }
    }
    s[0][threadIdx.y][threadIdx.x] = a;
    s[1][threadIdx.y][threadIdx.x] = bb;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        for (int i = 1; i < 8; ++i) { a += s[0][i][threadIdx.x]; bb += s[1][i][threadIdx.x]; }
        dw[c] = cvt<TW>(a);
        if (db != nullptr) db[c] = cvt<TW>(bb);
    }
}

// dw/db straight from dy and x_out (generic + naive paths). Block = 32 columns x 8 row-groups.
template <typename TX, typename TY, typename TW>
__global__ void ln_gamma_beta_generic(const TY* __restrict__ dy, const TX* __restrict__ xo,
                                      const acc_t<TX>* __restrict__ mean, const acc_t<TX>* __restrict__ rstd,
                                      int M, int C, TW* __restrict__ dw, TW* __restrict__ db) {
    using A = acc_t<TX>;
    __shared__ A s[2][8][33];
    const int c = blockIdx.x * 32 + threadIdx.x;
    A a = 0, bb = 0;
    if (c < C) {
        for (int r = threadIdx.y; r < M; r += 8) {
            const size_t i = (size_t)r * C + c;
            const A d = cvt<A>(dy[i]);
            a += d * (cvt<A>(xo[i]) - mean[r]) * rstd[r];
            bb += d;
        }
    }
    s[0][threadIdx.y][threadIdx.x] = a;
    s[1][threadIdx.y][threadIdx.x] = bb;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        for (int i = 1; i < 8; ++i) { a += s[0][i][threadIdx.x]; bb += s[1][i][threadIdx.x]; }
        dw[c] = cvt<TW>(a);
        if (db != nullptr) db[c] = cvt<TW>(bb);
    }
}

template <typename TX, typename TH, typename TY, typename TW>
__global__ void __launch_bounds__(kWarps * 32)
residual_ln_bwd_generic(const TY* __restrict__ dy, const TX* __restrict__ gx, const TX* __restrict__ xo,
                        const acc_t<TX>* __restrict__ mean, const acc_t<TX>* __restrict__ rstd,
                        const TW* __restrict__ w, TX* __restrict__ dx, TH* __restrict__ dh, int M, int C) {
    using A = acc_t<TX>;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row >= M) return;
    const size_t off = (size_t)row * C;
    const A mu = mean[row], rs = rstd[row];
    A s1 = 0, s2 = 0;
    for (int c = lane; c < C; c += 32) {
        const A g = mul_rn(cvt<A>(dy[off + c]), cvt<A>(w[c]));
        s1 += g;
        s2 += g * (cvt<A>(xo[off + c]) - mu) * rs;
    }
    s1 = warp_sum(s1) / C;
    s2 = warp_sum(s2) / C;
    for (int c = lane; c < C; c += 32) {
        const A g = mul_rn(cvt<A>(dy[off + c]), cvt<A>(w[c]));
        const A xh = (cvt<A>(xo[off + c]) - mu) * rs;
        A r = rs * (g - s1 - xh * s2);
        if (gx != nullptr) r += cvt<A>(gx[off + c]);
        dx[off + c] = cvt<TX>(r);
        if (dh != nullptr) dh[off + c] = cvt<TH>(r);
    }
}

template <typename TX, typename TH, typename TY, typename TW>
__global__ void residual_ln_bwd_naive(const TY* dy, const TX* gx, const TX* xo, const acc_t<TX>* mean,
                                      const acc_t<TX>* rstd, const TW* w, TX* dx, TH* dh, int M, int C) {
    using A = acc_t<TX>;
    extern __shared__ unsigned char smem_raw[];
    A* smem = reinterpret_cast<A*>(smem_raw);
    const int row = blockIdx.x;
    const size_t off = (size_t)row * C;
    const A mu = mean[row], rs = rstd[row];
    A s1 = 0, s2 = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) s1 += mul_rn(cvt<A>(dy[off + c]), cvt<A>(w[c]));
    s1 = block_sum_naive(s1, smem) / C;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
        s2 += mul_rn(cvt<A>(dy[off + c]), cvt<A>(w[c])) * (cvt<A>(xo[off + c]) - mu) * rs;
    s2 = block_sum_naive(s2, smem) / C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const A g = mul_rn(cvt<A>(dy[off + c]), cvt<A>(w[c]));
        A r = rs * (g - s1 - (cvt<A>(xo[off + c]) - mu) * rs * s2);
        if (gx != nullptr) r += cvt<A>(gx[off + c]);
        dx[off + c] = cvt<TX>(r);
        if (dh != nullptr) dh[off + c] = cvt<TH>(r);
    }
}

// --------------------------------------------------------------------------------------------
// host side
// --------------------------------------------------------------------------------------------
namespace {

constexpr int kNaiveThreads = 256;

int reg_chunks(int C) {  // 0 = does not fit the register path
    const int need = (C + 32 * kVec - 1) / (32 * kVec);
    for (int ch : {1, 2, 4, 8})
        if (need <= ch) return ch;
    return 0;
}

template <typename F>
void dispatch_types(at::ScalarType sx, at::ScalarType sh, at::ScalarType sy, at::ScalarType sw, F&& f) {
    if (sx == at::kDouble || sh == at::kDouble || sy == at::kDouble || sw == at::kDouble) {
        TORCH_CHECK(sx == at::kDouble && sh == at::kDouble && sy == at::kDouble && sw == at::kDouble,
                    "residual_layernorm: float64 is supported only when every tensor is float64");
        f(double{}, double{}, double{}, double{});
        return;
    }
    dispatch_f32_bf16(sx, "x", [&](auto tx) {
        dispatch_f32_bf16(sh, "h", [&](auto th) {
            dispatch_f32_bf16(sy, "y", [&](auto ty) {
                dispatch_f32_bf16(sw, "weight", [&](auto tw) { f(tx, th, ty, tw); });
            });
        });
    });
}

template <typename T>
const T* cptr(const at::Tensor& t) { return t.defined() ? reinterpret_cast<const T*>(t.data_ptr()) : nullptr; }
template <typename T>
T* mptr(const at::Tensor& t) { return t.defined() ? reinterpret_cast<T*>(t.data_ptr()) : nullptr; }

bool all_aligned(std::initializer_list<at::Tensor> ts) {
    for (const auto& t : ts)
        if (t.defined() && !aligned(t.data_ptr(), t.element_size() * kVec)) return false;
    return true;
}

}  // namespace

// impl: 0 = auto (reg if eligible else generic), 1 = generic, 2 = naive
std::vector<at::Tensor> residual_ln_fwd(const at::Tensor& x, const at::Tensor& h, const at::Tensor& w,
                                        const c10::optional<at::Tensor>& b_opt, double eps,
                                        at::ScalarType y_dtype, int64_t impl) {
    check_cuda_contig(x, "x");
    check_cuda_contig(h, "h");
    check_cuda_contig(w, "weight");
    TORCH_CHECK(x.sizes() == h.sizes(), "x and h must have the same shape");
    TORCH_CHECK(x.dim() >= 1 && w.dim() == 1 && w.size(0) == x.size(-1), "weight must be [C] with C = x.size(-1)");
    at::Tensor b;
    if (b_opt.has_value() && b_opt->defined()) {
        b = *b_opt;
        check_cuda_contig(b, "bias");
        TORCH_CHECK(b.sizes() == w.sizes() && b.scalar_type() == w.scalar_type(), "bias must match weight shape/dtype");
    }
    TORCH_CHECK(x.get_device() == h.get_device() && x.get_device() == w.get_device(), "tensors on different devices");
    const int C = x.size(-1);
    const int M = C > 0 ? x.numel() / C : 0;
    const auto acc_dtype = x.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
    auto xo = at::empty_like(x);
    auto y = at::empty(x.sizes(), x.options().dtype(y_dtype));
    auto mean = at::empty({M}, x.options().dtype(acc_dtype));
    auto rstd = at::empty({M}, x.options().dtype(acc_dtype));
    if (M == 0 || C == 0) return {xo, y, mean, rstd};

    const at::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int chunks = reg_chunks(C);
    const bool reg_ok = impl == 0 && C % kVec == 0 && chunks > 0 && all_aligned({x, h, w, b, xo, y});

    dispatch_types(x.scalar_type(), h.scalar_type(), y_dtype, w.scalar_type(), [&](auto tx, auto th, auto ty, auto tw) {
        using TX = decltype(tx); using TH = decltype(th); using TY = decltype(ty); using TW = decltype(tw);
        using A = acc_t<TX>;
        auto args = std::make_tuple(cptr<TX>(x), cptr<TH>(h), cptr<TW>(w), cptr<TW>(b), mptr<TX>(xo), mptr<TY>(y),
                                    mptr<A>(mean), mptr<A>(rstd), M, C, (A)eps);
        const dim3 grid((M + kWarps - 1) / kWarps), block(kWarps * 32);
        if (impl == 2) {
            std::apply([&](auto... a) {
                residual_ln_fwd_naive<TX, TH, TY, TW><<<M, kNaiveThreads, kNaiveThreads * sizeof(A), stream>>>(a...);
            }, args);
        } else if (reg_ok) {
            std::apply([&](auto... a) {
                switch (chunks) {
                    case 1: residual_ln_fwd_reg<TX, TH, TY, TW, 1><<<grid, block, 0, stream>>>(a...); break;
                    case 2: residual_ln_fwd_reg<TX, TH, TY, TW, 2><<<grid, block, 0, stream>>>(a...); break;
                    case 4: residual_ln_fwd_reg<TX, TH, TY, TW, 4><<<grid, block, 0, stream>>>(a...); break;
                    default: residual_ln_fwd_reg<TX, TH, TY, TW, 8><<<grid, block, 0, stream>>>(a...); break;
                }
            }, args);
        } else {
            std::apply([&](auto... a) {
                residual_ln_fwd_generic<TX, TH, TY, TW><<<grid, block, 0, stream>>>(a...);
            }, args);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return {xo, y, mean, rstd};
}

// Returns {dx, dh, dw, db}. dh is undefined when h_dtype == x's dtype (caller reuses dx, as
// eager AddBackward does); db is undefined when has_bias is false.
std::vector<at::Tensor> residual_ln_bwd(const at::Tensor& dy, const c10::optional<at::Tensor>& gx_opt,
                                        const at::Tensor& xo, const at::Tensor& mean, const at::Tensor& rstd,
                                        const at::Tensor& w, bool has_bias, at::ScalarType h_dtype, int64_t impl) {
    check_cuda_contig(dy, "dy");
    check_cuda_contig(xo, "x_out");
    check_cuda_contig(w, "weight");
    TORCH_CHECK(dy.sizes() == xo.sizes(), "dy and x_out must have the same shape");
    at::Tensor gx;
    if (gx_opt.has_value() && gx_opt->defined()) {
        gx = *gx_opt;
        check_cuda_contig(gx, "grad_x_out");
        TORCH_CHECK(gx.sizes() == xo.sizes() && gx.scalar_type() == xo.scalar_type(), "grad_x_out must match x_out");
    }
    TORCH_CHECK(mean.is_contiguous() && rstd.is_contiguous(), "mean/rstd must be contiguous");
    const int C = xo.size(-1);
    const int M = C > 0 ? xo.numel() / C : 0;
    auto dx = at::empty_like(xo);
    at::Tensor dh;
    if (h_dtype != xo.scalar_type()) dh = at::empty(xo.sizes(), xo.options().dtype(h_dtype));
    auto dw = at::empty_like(w);
    at::Tensor db;
    if (has_bias) db = at::empty_like(w);
    if (M == 0 || C == 0) {
        dw.zero_();
        if (has_bias) db.zero_();
        return {dx, dh, dw, db};
    }

    const at::cuda::CUDAGuard guard(xo.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int chunks = reg_chunks(C);
    const size_t acc_size = xo.scalar_type() == at::kDouble ? 8 : 4;
    const size_t reg_smem = 2 * kWarps * (size_t)C * acc_size;
    const bool reg_ok = impl == 0 && C % kVec == 0 && chunks > 0 && reg_smem <= 48 * 1024 &&
                        all_aligned({dy, gx, xo, w, dx, dh});
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    dispatch_types(xo.scalar_type(), h_dtype, dy.scalar_type(), w.scalar_type(), [&](auto tx, auto th, auto ty, auto tw) {
        using TX = decltype(tx); using TH = decltype(th); using TY = decltype(ty); using TW = decltype(tw);
        using A = acc_t<TX>;
        const auto* pdy = cptr<TY>(dy); const auto* pgx = cptr<TX>(gx); const auto* pxo = cptr<TX>(xo);
        const auto* pm = cptr<A>(mean); const auto* pr = cptr<A>(rstd); const auto* pw = cptr<TW>(w);
        auto* pdx = mptr<TX>(dx); auto* pdh = mptr<TH>(dh);
        if (reg_ok) {
            // persistent: enough blocks to fill the GPU, grid-stride over rows
            const int G = std::max(1, std::min((M + kWarps - 1) / kWarps, sms * 8));
            auto part = at::empty({has_bias ? 2 : 1, G, C}, xo.options().dtype(acc_size == 8 ? at::kDouble : at::kFloat));
            A* dwp = mptr<A>(part);
            A* dbp = has_bias ? dwp + (size_t)G * C : nullptr;
            auto launch = [&](auto kern) {
                kern<<<G, kWarps * 32, reg_smem, stream>>>(pdy, pgx, pxo, pm, pr, pw, pdx, pdh, dwp, dbp, M, C);
            };
            switch (chunks) {
                case 1: launch(residual_ln_bwd_reg<TX, TH, TY, TW, 1>); break;
                case 2: launch(residual_ln_bwd_reg<TX, TH, TY, TW, 2>); break;
                case 4: launch(residual_ln_bwd_reg<TX, TH, TY, TW, 4>); break;
                default: launch(residual_ln_bwd_reg<TX, TH, TY, TW, 8>); break;
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            ln_col_reduce<A, TW><<<(C + 31) / 32, dim3(32, 8), 0, stream>>>(dwp, dbp, G, C, mptr<TW>(dw), mptr<TW>(db));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            if (impl == 2) {
                residual_ln_bwd_naive<TX, TH, TY, TW><<<M, kNaiveThreads, kNaiveThreads * sizeof(A), stream>>>(
                    pdy, pgx, pxo, pm, pr, pw, pdx, pdh, M, C);
            } else {
                residual_ln_bwd_generic<TX, TH, TY, TW><<<(M + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
                    pdy, pgx, pxo, pm, pr, pw, pdx, pdh, M, C);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            ln_gamma_beta_generic<TX, TY, TW><<<(C + 31) / 32, dim3(32, 8), 0, stream>>>(
                pdy, pxo, pm, pr, M, C, mptr<TW>(dw), mptr<TW>(db));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    });
    return {dx, dh, dw, db};
}

}  // namespace fused
