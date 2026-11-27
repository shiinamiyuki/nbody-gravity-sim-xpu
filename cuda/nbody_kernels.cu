// =============================================================================
// Educational High-Performance N-Body Gravity CUDA Kernels
//
// Unified C++ template kernels instantiated for three precision modes:
//   - double : Native IEEE-754 fp64 (datacenter GPUs: A100/H100/B200)
//   - df32   : Double-FP32 (Dekker-Knuth double-single, ~46-48 bit precision via
//              pure FP32 FMA hardware — fast on consumer GPUs like RTX 5090)
//   - float  : Native fp32 (maximum throughput)
// =============================================================================

#define DIRECT_BLOCK_SIZE 128
#define BH_BLOCK_SIZE 128
#define P2P_BLOCK_SIZE 128
#define P2P_WARPS_PER_BLOCK 4
#define FMM_WARP_BLOCK_SIZE 128
#define FMM_WARPS_PER_BLOCK 4
#define FMM_DTT_BLOCK_SIZE 256
#define FMM_SCAN_BLOCK_SIZE 256
#define M2L_BLOCK_SIZE 128
#define M2L_WARPS_PER_BLOCK 4

// =============================================================================
// 1. Double-FP32 (df32) Type & Fast High-Accuracy Operators (~46-48 bit)
// =============================================================================

struct __align__(8) df32 {
    float hi;
    float lo;

    __device__ __forceinline__ df32() = default;
    __device__ __forceinline__ explicit df32(float v) : hi(v), lo(0.0f) {}
    __device__ __forceinline__ df32(float h, float l) : hi(h), lo(l) {}
    __device__ __forceinline__ explicit df32(int v) : hi((float)v), lo(0.0f) {}
};

// Knuth TwoSum: exact error-free s + e = a + b using IEEE round-to-nearest intrinsics
// to prevent compiler reassociation or FMA contraction.
__device__ __forceinline__ df32 two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float v = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return df32(s, e);
}

// FastTwoSum (requires |a| >= |b|): 3 instructions.
__device__ __forceinline__ df32 quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return df32(s, e);
}

// Exact TwoProd using single-cycle hardware FMA: p + e = a * b.
__device__ __forceinline__ df32 two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return df32(p, e);
}

__device__ __forceinline__ df32 operator-(df32 a) {
    return df32(-a.hi, -a.lo);
}

// IEEE-style sloppy df32 add: 11 FP32 instructions (~46-47 bit accuracy).
__device__ __forceinline__ df32 operator+(df32 a, df32 b) {
    df32 s = two_sum(a.hi, b.hi);
    float lo = __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo));
    return quick_two_sum(s.hi, lo);
}

__device__ __forceinline__ df32 operator-(df32 a, df32 b) {
    df32 s = two_sum(a.hi, -b.hi);
    float lo = __fadd_rn(s.lo, __fsub_rn(a.lo, b.lo));
    return quick_two_sum(s.hi, lo);
}

// Fused df32 multiply: 7 FP32 instructions.
__device__ __forceinline__ df32 operator*(df32 a, df32 b) {
    df32 p = two_prod(a.hi, b.hi);
    float lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return quick_two_sum(p.hi, lo);
}

__device__ __forceinline__ df32 operator*(df32 a, float b) {
    df32 p = two_prod(a.hi, b);
    float lo = __fmaf_rn(a.lo, b, p.lo);
    return quick_two_sum(p.hi, lo);
}

__device__ __forceinline__ df32& operator+=(df32& a, df32 b) { a = a + b; return a; }
__device__ __forceinline__ df32& operator-=(df32& a, df32 b) { a = a - b; return a; }

// =============================================================================
// 2. Scalar Math & Warp Shuffle Overloads (Unified Interface)
// =============================================================================

__device__ __forceinline__ float  scalar_sqr(float x)  { return x * x; }
__device__ __forceinline__ double scalar_sqr(double x) { return x * x; }
__device__ __forceinline__ df32   scalar_sqr(df32 a) {
    df32 p = two_prod(a.hi, a.hi);
    float lo = __fmaf_rn(__fadd_rn(a.hi, a.hi), a.lo, p.lo);
    return quick_two_sum(p.hi, lo);
}

__device__ __forceinline__ float  scalar_rsqrt(float x)  { return rsqrtf(x); }
__device__ __forceinline__ double scalar_rsqrt(double x) { return rsqrt(x); }
__device__ __forceinline__ df32   scalar_rsqrt(df32 x) {
    // 1 FMA Newton-Raphson step from hardware rsqrtf(x.hi) -> ~46 bits in 10 FP32 + 1 SFU ops.
    float y0 = rsqrtf(x.hi);
    df32 y2 = two_prod(y0, y0);
    float e1 = __fmaf_rn(-x.hi, y2.hi, 1.0f);
    float e2 = __fmaf_rn(-x.hi, y2.lo, e1);
    float res = __fmaf_rn(-x.lo, y2.hi, e2);
    return quick_two_sum(y0, __fmul_rn(__fmul_rn(0.5f, y0), res));
}

__device__ __forceinline__ float  scalar_rcp(float x)  { return 1.0f / x; }
__device__ __forceinline__ double scalar_rcp(double x) { return 1.0 / x; }
__device__ __forceinline__ df32   scalar_rcp(df32 x) {
    float y0 = __frcp_rn(x.hi);
    float e1 = __fmaf_rn(-x.hi, y0, 1.0f);
    float res = __fmaf_rn(-x.lo, y0, e1);
    return quick_two_sum(y0, __fmul_rn(y0, res));
}

template <typename T>
__device__ __forceinline__ T scalar_rcp_int(int k);
template <>
__device__ __forceinline__ float scalar_rcp_int<float>(int k) { return 1.0f / (float)k; }
template <>
__device__ __forceinline__ double scalar_rcp_int<double>(int k) { return 1.0 / (double)k; }
template <>
__device__ __forceinline__ df32 scalar_rcp_int<df32>(int k) {
    float kf = (float)k;
    float y0 = __frcp_rn(kf);
    float res = __fmaf_rn(-kf, y0, 1.0f);
    return quick_two_sum(y0, __fmul_rn(y0, res));
}

__device__ __forceinline__ float  scalar_to_float(float x)  { return x; }
__device__ __forceinline__ float  scalar_to_float(double x) { return (float)x; }
__device__ __forceinline__ float  scalar_to_float(df32 x)   { return x.hi; }

__device__ __forceinline__ bool bh_test_accept(
    double size2, double theta2,
    double dx, double dy, double dz,
    double& out_d2
) {
    out_d2 = dx * dx + dy * dy + dz * dz;
    return size2 < theta2 * out_d2;
}
__device__ __forceinline__ bool bh_test_accept(
    float size2, float theta2,
    float dx, float dy, float dz,
    float& out_d2
) {
    out_d2 = dx * dx + dy * dy + dz * dz;
    return size2 < theta2 * out_d2;
}
__device__ __forceinline__ bool bh_test_accept(
    float size2, float theta2,
    df32 dx, df32 dy, df32 dz,
    df32& out_d2
) {
    float d2_approx = dx.hi * dx.hi + dy.hi * dy.hi + dz.hi * dz.hi;
    if (size2 < theta2 * d2_approx) {
        out_d2 = scalar_sqr(dx) + scalar_sqr(dy) + scalar_sqr(dz);
        return true;
    }
    return false;
}

__device__ __forceinline__ float shfl_val(unsigned int mask, float v, int src_lane) {
    return __shfl_sync(mask, v, src_lane);
}
__device__ __forceinline__ double shfl_val(unsigned int mask, double v, int src_lane) {
    return __shfl_sync(mask, v, src_lane);
}
__device__ __forceinline__ df32 shfl_val(unsigned int mask, df32 v, int src_lane) {
    return df32(__shfl_sync(mask, v.hi, src_lane), __shfl_sync(mask, v.lo, src_lane));
}

__device__ __forceinline__ float shfl_down_val(unsigned int mask, float v, int delta) {
    return __shfl_down_sync(mask, v, delta);
}
__device__ __forceinline__ double shfl_down_val(unsigned int mask, double v, int delta) {
    return __shfl_down_sync(mask, v, delta);
}
__device__ __forceinline__ df32 shfl_down_val(unsigned int mask, df32 v, int delta) {
    return df32(__shfl_down_sync(mask, v.hi, delta), __shfl_down_sync(mask, v.lo, delta));
}

// =============================================================================
// 3. Packed Vectorized Data Types (128-bit LDG/STG Friendly)
// =============================================================================

template <typename T>
struct __align__(16) Body4 {
    T x;
    T y;
    T z;
    T m;
};

template <typename T>
struct __align__(16) Out4 {
    T ax;
    T ay;
    T az;
    T pot;
};

template <typename T>
struct Complex2 {
    T re;
    T im;
};

template <>
struct __align__(8) Complex2<float> {
    float re;
    float im;
};

template <>
struct __align__(16) Complex2<df32> {
    df32 re;
    df32 im;
};

template <>
struct __align__(16) Complex2<double> {
    double re;
    double im;
};

struct __align__(16) BhNodeMetaF32 {
    int start;
    int end;
    int subtree_end;
    float size2;
};

struct __align__(16) BhNodeMetaF64 {
    double size2;
    int start;
    int end;
    int subtree_end;
    int _pad0;
    int _pad1;
    int _pad2;
};

struct __align__(8) Int2 {
    int x;
    int y;
};

struct __align__(16) P2pTile {
    int start;
    int end;
    int leaf_nid;
    int _pad;
};

// Exact IEEE-754 double node geometry for bit-exact GPU FMM MAC boundary fallback.
struct __align__(16) FmmNodeMac {
    double cx;
    double cy;
    double cz;
    double max_radius;
};

// Compact 16-byte FP32 node geometry (root-centered & power-of-2 scaled) for fast
// squared-distance MAC filtering (single LDG.E.128, avoids FP64 pipe on consumer GPUs).
struct __align__(16) FmmNodeMacF32 {
    float cx;
    float cy;
    float cz;
    float max_radius;
};

// Compact 16-byte FMM octree topology record (single LDG.E.128).
struct __align__(16) FmmNodeTopo {
    int start;
    int end;
    int subtree_end;
    int depth;
};

// Fused df32 multiply-accumulate: acc += a * b (15 ops vs 18 ops, skips intermediate renorm).
__device__ __forceinline__ void df32_fma_acc(df32& acc, df32 a, df32 b) {
    df32 p = two_prod(a.hi, b.hi);
    float p_lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    df32 s = two_sum(acc.hi, p.hi);
    float lo = __fadd_rn(s.lo, __fadd_rn(acc.lo, p_lo));
    acc = quick_two_sum(s.hi, lo);
}

__device__ __forceinline__ void df32_fnma_acc(df32& acc, df32 a, df32 b) {
    df32 p = two_prod(a.hi, b.hi);
    float p_lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    df32 s = two_sum(acc.hi, -p.hi);
    float lo = __fadd_rn(s.lo, __fsub_rn(acc.lo, p_lo));
    acc = quick_two_sum(s.hi, lo);
}

template <typename T>
__device__ __forceinline__ void fma_acc(T& acc, T a, T b) { acc += a * b; }
template <>
__device__ __forceinline__ void fma_acc<df32>(df32& acc, df32 a, df32 b) { df32_fma_acc(acc, a, b); }

template <typename T>
__device__ __forceinline__ void fnma_acc(T& acc, T a, T b) { acc -= a * b; }
template <>
__device__ __forceinline__ void fnma_acc<df32>(df32& acc, df32 a, df32 b) { df32_fnma_acc(acc, a, b); }

template <typename T>
__device__ __forceinline__ void accumulate_pair(
    T xi, T yi, T zi,
    T xj, T yj, T zj, T mj,
    T eps2,
    T& ax, T& ay, T& az, T& pot
) {
    T dx = xj - xi;
    T dy = yj - yi;
    T dz = zj - zi;
    T r2 = scalar_sqr(dx) + scalar_sqr(dy) + scalar_sqr(dz) + eps2;
    T inv_r = scalar_rsqrt(r2);
    T m_inv_r = mj * inv_r;
    T factor = m_inv_r * scalar_sqr(inv_r);
    ax += dx * factor;
    ay += dy * factor;
    az += dz * factor;
    pot -= m_inv_r;
}

// Specialized fused df32 gravity pair (~138 FP32 ops vs 169 ops, ~46-47 bit accuracy).
template <>
__device__ __forceinline__ void accumulate_pair<df32>(
    df32 xi, df32 yi, df32 zi,
    df32 xj, df32 yj, df32 zj, df32 mj,
    df32 eps2,
    df32& ax, df32& ay, df32& az, df32& pot
) {
    df32 dx = xj - xi;
    df32 dy = yj - yi;
    df32 dz = zj - zi;

    // Unnormalized non-negative squares + single combined r2 error sum (saves 19 FP32 ops).
    df32 x2 = two_prod(dx.hi, dx.hi);
    x2.lo = __fmaf_rn(__fadd_rn(dx.hi, dx.hi), dx.lo, x2.lo);
    df32 y2 = two_prod(dy.hi, dy.hi);
    y2.lo = __fmaf_rn(__fadd_rn(dy.hi, dy.hi), dy.lo, y2.lo);
    df32 z2 = two_prod(dz.hi, dz.hi);
    z2.lo = __fmaf_rn(__fadd_rn(dz.hi, dz.hi), dz.lo, z2.lo);

    df32 sxy = two_sum(x2.hi, y2.hi);
    df32 sze = two_sum(z2.hi, eps2.hi);
    df32 r2h = two_sum(sxy.hi, sze.hi);
    float r2_lo = __fadd_rn(
        __fadd_rn(__fadd_rn(sxy.lo, sze.lo), r2h.lo),
        __fadd_rn(__fadd_rn(x2.lo, y2.lo), __fadd_rn(z2.lo, eps2.lo))
    );

    df32 inv_r = scalar_rsqrt(df32(r2h.hi, r2_lo));
    df32 m_inv_r = mj * inv_r;

    // Unnormalized inv_r^2 fed directly into factor = m_inv_r * inv_r^2 (saves 3 ops).
    df32 inv_r2 = two_prod(inv_r.hi, inv_r.hi);
    inv_r2.lo = __fmaf_rn(__fadd_rn(inv_r.hi, inv_r.hi), inv_r.lo, inv_r2.lo);
    df32 factor = m_inv_r * inv_r2;

    df32_fma_acc(ax, dx, factor);
    df32_fma_acc(ay, dy, factor);
    df32_fma_acc(az, dz, factor);
    pot -= m_inv_r;
}

// =============================================================================
// 4. Direct O(N^2) 2D Split-K Shared-Memory Tiled Kernel (2 Targets / Thread)
// =============================================================================

template <typename T>
__device__ __forceinline__ void direct_impl(
    const Body4<T>* __restrict__ bodies,
    Out4<T>* __restrict__ out,
    int n,
    T g,
    T eps2
) {
    __shared__ Body4<T> s_body[DIRECT_BLOCK_SIZE];

    // 2 target particles per thread halves shared memory traffic and doubles ILP.
    int base_i = blockIdx.x * (2 * DIRECT_BLOCK_SIZE) + threadIdx.x;
    int i0 = base_i;
    int i1 = base_i + DIRECT_BLOCK_SIZE;
    bool a0 = (i0 < n);
    bool a1 = (i1 < n);

    Body4<T> b0 = a0 ? bodies[i0] : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
    Body4<T> b1 = a1 ? bodies[i1] : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};

    T x0 = b0.x, y0 = b0.y, z0 = b0.z;
    T x1 = b1.x, y1 = b1.y, z1 = b1.z;
    T ax0 = T(0.0f), ay0 = T(0.0f), az0 = T(0.0f), pot0 = T(0.0f);
    T ax1 = T(0.0f), ay1 = T(0.0f), az1 = T(0.0f), pot1 = T(0.0f);

    int num_tiles = (n + DIRECT_BLOCK_SIZE - 1) / DIRECT_BLOCK_SIZE;
    int split_k = gridDim.y;
    int by = blockIdx.y;
    int tile_beg = (num_tiles * by) / split_k;
    int tile_end = (num_tiles * (by + 1)) / split_k;

    int diag_tile0 = blockIdx.x * 2;
    int diag_tile1 = diag_tile0 + 1;

    for (int t = tile_beg; t < tile_end; ++t) {
        int tile_start = t * DIRECT_BLOCK_SIZE;
        int j_load = tile_start + threadIdx.x;
        s_body[threadIdx.x] = (j_load < n)
            ? bodies[j_load]
            : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
        __syncthreads();

        int count = n - tile_start;
        if (count > DIRECT_BLOCK_SIZE) count = DIRECT_BLOCK_SIZE;

        bool is_full_offdiag = (count == DIRECT_BLOCK_SIZE) && (t != diag_tile0) && (t != diag_tile1);
        if (is_full_offdiag && a0 && a1) {
            #pragma unroll 8
            for (int k = 0; k < DIRECT_BLOCK_SIZE; ++k) {
                Body4<T> sj = s_body[k];
                accumulate_pair(x0, y0, z0, sj.x, sj.y, sj.z, sj.m, eps2, ax0, ay0, az0, pot0);
                accumulate_pair(x1, y1, z1, sj.x, sj.y, sj.z, sj.m, eps2, ax1, ay1, az1, pot1);
            }
        } else {
            if (a0) {
                for (int k = 0; k < count; ++k) {
                    if (tile_start + k == i0) continue;
                    Body4<T> sj = s_body[k];
                    accumulate_pair(x0, y0, z0, sj.x, sj.y, sj.z, sj.m, eps2, ax0, ay0, az0, pot0);
                }
            }
            if (a1) {
                for (int k = 0; k < count; ++k) {
                    if (tile_start + k == i1) continue;
                    Body4<T> sj = s_body[k];
                    accumulate_pair(x1, y1, z1, sj.x, sj.y, sj.z, sj.m, eps2, ax1, ay1, az1, pot1);
                }
            }
        }
        __syncthreads();
    }

    if (split_k == 1) {
        if (a0) out[i0] = Out4<T>{g * ax0, g * ay0, g * az0, g * pot0};
        if (a1) out[i1] = Out4<T>{g * ax1, g * ay1, g * az1, g * pot1};
    } else {
        long long base_out = (long long)by * n;
        if (a0) out[base_out + i0] = Out4<T>{ax0, ay0, az0, pot0};
        if (a1) out[base_out + i1] = Out4<T>{ax1, ay1, az1, pot1};
    }
}

template <typename T>
__device__ __forceinline__ void direct_reduce_impl(
    const Out4<T>* __restrict__ partial,
    Out4<T>* __restrict__ out,
    int n,
    int split_k,
    T g
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T ax = T(0.0f), ay = T(0.0f), az = T(0.0f), pot = T(0.0f);
    for (int k = 0; k < split_k; ++k) {
        Out4<T> p = partial[(long long)k * n + i];
        ax += p.ax;
        ay += p.ay;
        az += p.az;
        pot += p.pot;
    }
    out[i] = Out4<T>{g * ax, g * ay, g * az, g * pot};
}

// =============================================================================
// 5. Barnes-Hut O(N log N) Stackless DFS Rope Kernel (Zero Shared Memory)
// =============================================================================

template <typename T, typename MetaT, typename MacT>
__device__ __forceinline__ void barnes_hut_impl(
    const Body4<T>* __restrict__ bodies,
    const Body4<T>* __restrict__ node_com,
    const MetaT* __restrict__ node_meta,
    const int* __restrict__ perm,
    Out4<T>* __restrict__ out,
    int n,
    int num_nodes,
    MacT theta2,
    T g,
    T eps2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (i < n);
    int lane = threadIdx.x & 31;

    unsigned int active_mask = __ballot_sync(0xffffffffu, active);
    if (active_mask == 0u) return;

    Body4<T> me = active ? bodies[i] : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
    T xi = me.x, yi = me.y, zi = me.z;
    T ax = T(0.0f), ay = T(0.0f), az = T(0.0f), pot = T(0.0f);

    // Stackless DFS pre-order rope traversal:
    // Every lane tracks `skip_until`; accepting node `nid` sets `skip_until = meta.subtree_end`.
    // Because DFS intervals are strictly nested, `nid` never overshoots an active `skip_until`.
    int skip_until = active ? 0 : num_nodes;
    int nid = 0;

    while (nid < num_nodes) {
        MetaT meta = node_meta[nid];
        bool participating = (nid >= skip_until);

        if (meta.subtree_end == nid + 1) {
            // Leaf node: warp-cooperative coalesced load + shuffle broadcast.
            if (__ballot_sync(0xffffffffu, participating) != 0u) {
                int start = meta.start;
                int end = meta.end;
                bool self_leaf = participating && (i >= start && i < end);

                for (int base = start; base < end; base += 32) {
                    int j_load = base + lane;
                    Body4<T> sb = (j_load < end)
                        ? bodies[j_load]
                        : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
                    int count = end - base;
                    if (count > 32) count = 32;

                    for (int k = 0; k < count; ++k) {
                        T bx = shfl_val(0xffffffffu, sb.x, k);
                        T by = shfl_val(0xffffffffu, sb.y, k);
                        T bz = shfl_val(0xffffffffu, sb.z, k);
                        T bm = shfl_val(0xffffffffu, sb.m, k);
                        if (participating && (!self_leaf || (base + k != i))) {
                            accumulate_pair(xi, yi, zi, bx, by, bz, bm, eps2, ax, ay, az, pot);
                        }
                    }
                }
            }
            nid = meta.subtree_end;
            continue;
        }

        // Internal node.
        bool inside = participating && (i >= meta.start && i < meta.end);
        bool test_mac = participating && !inside;
        bool need_open = inside;

        if (__ballot_sync(0xffffffffu, test_mac) != 0u) {
            Body4<T> com = node_com[nid];
            if (test_mac) {
                T dx = com.x - xi;
                T dy = com.y - yi;
                T dz = com.z - zi;
                T d2;
                if (bh_test_accept(meta.size2, theta2, dx, dy, dz, d2)) {
                    T r2 = d2 + eps2;
                    T inv_r = scalar_rsqrt(r2);
                    T m_inv_r = com.m * inv_r;
                    T factor = m_inv_r * scalar_sqr(inv_r);
                    ax += dx * factor;
                    ay += dy * factor;
                    az += dz * factor;
                    pot -= m_inv_r;
                    skip_until = meta.subtree_end;
                } else {
                    need_open = true;
                }
            }
        }

        unsigned int open_mask = __ballot_sync(0xffffffffu, need_open);
        nid = (open_mask != 0u) ? (nid + 1) : meta.subtree_end;
    }

    if (active) {
        int orig = perm[i];
        out[orig] = Out4<T>{g * ax, g * ay, g * az, g * pot};
    }
}

// =============================================================================
// 6. Fully-GPU 3D Solid-Harmonics FMM Helpers (Exact Rope DTT + Regular Harmonics)
// =============================================================================

__device__ __forceinline__ int h_idx(int n, int m) {
    return (n * (n + 1)) / 2 + m;
}

__device__ __forceinline__ void decode_lq(int tid, int* out_l, int* out_q) {
    int l = 0;
    while (((l + 1) * (l + 2)) / 2 <= tid) l++;
    *out_l = l;
    *out_q = tid - (l * (l + 1)) / 2;
}

// Exact IEEE-754 f64 FMM MAC matching CPU `fmm_mac` bit-for-bit (used only on rare
// FP32 boundary band or very deep/near-coincident pairs).
__device__ __forceinline__ bool fmm_mac_exact(
    const FmmNodeMac& s,
    const FmmNodeMac& t,
    int src,
    int tgt,
    double theta,
    double soft_guard,
    double& out_d
) {
    if (src == tgt) {
        out_d = 0.0;
        return false;
    }
    double dx = t.cx - s.cx;
    double dy = t.cy - s.cy;
    double dz = t.cz - s.cz;
    double d = sqrt(dx * dx + dy * dy + dz * dz);
    out_d = d;
    if (d == 0.0) return false;
    double r_sum = s.max_radius + t.max_radius;
    return (r_sum < theta * d) && (soft_guard == 0.0 || (r_sum + soft_guard < d));
}

// Fast FP32 MAC filter with provably exact FP64 fallback on the tiny boundary band
// (~0.01% of pairs). Zero FP64 instructions on the fast path, works at all tree depths
// (even deep inside a Plummer core), while maintaining 100% bit-exact parity with CPU `fmm_mac`.
__device__ __forceinline__ bool fmm_mac_fast(
    const FmmNodeMacF32& s_f32,
    const FmmNodeMacF32& t_f32,
    const FmmNodeMac* __restrict__ node_mac,
    int src,
    int tgt,
    float theta_f32,
    float soft_guard_f32,
    double theta,
    double soft_guard,
    float& out_d_f32
) {
    if (src == tgt) {
        out_d_f32 = 0.0f;
        return false;
    }
    float dx = t_f32.cx - s_f32.cx;
    float dy = t_f32.cy - s_f32.cy;
    float dz = t_f32.cz - s_f32.cz;
    float d2 = dx * dx + dy * dy + dz * dz;
    float d = sqrtf(d2);
    out_d_f32 = d;

    if (d > 1e-30f) {
        float r_sum = s_f32.max_radius + t_f32.max_radius;
        float coord_mag = fmaxf(fmaxf(fabsf(t_f32.cx), fabsf(t_f32.cy)), fabsf(t_f32.cz));
        float err = 1e-6f * (coord_mag + d + r_sum + soft_guard_f32);
        float td = theta_f32 * d;
        if (soft_guard_f32 == 0.0f) {
            if (r_sum + err < td) return true;
            if (r_sum - err > td) return false;
        } else {
            float rs = r_sum + soft_guard_f32;
            if (r_sum + err < td && rs + err < d) return true;
            if (r_sum - err > td || rs - err > d) return false;
        }
    }
    double d_unused = 0.0;
    return fmm_mac_exact(node_mac[src], node_mac[tgt], src, tgt, theta, soft_guard, d_unused);
}

// Fast FP32 softening short-circuit check (`d + sqrt(3)*src_half <= soft_guard`) with
// exact FP64 boundary fallback.
__device__ __forceinline__ bool fmm_soft_short_circuit_fast(
    float d_f32,
    int d_s,
    const FmmNodeMacF32& t_f32,
    const FmmNodeMac* __restrict__ node_mac,
    int src,
    int tgt,
    float soft_guard_f32,
    float root_half_f32,
    double soft_guard,
    double root_half_size
) {
    if (soft_guard_f32 <= 0.0f) return false;
    const float SQRT3_F32 = 1.7320508f;
    float src_half = ldexpf(root_half_f32, -d_s);
    float val = d_f32 + SQRT3_F32 * src_half;
    float coord_mag = fmaxf(fmaxf(fabsf(t_f32.cx), fabsf(t_f32.cy)), fabsf(t_f32.cz));
    float err = 1e-6f * (coord_mag + val + soft_guard_f32);
    if (val + err <= soft_guard_f32) return true;
    if (val - err > soft_guard_f32) return false;
    FmmNodeMac s = node_mac[src];
    FmmNodeMac t = node_mac[tgt];
    double dx = t.cx - s.cx;
    double dy = t.cy - s.cy;
    double dz = t.cz - s.cz;
    double d_val = sqrt(dx * dx + dy * dy + dz * dz);
    return (d_val + 1.7320508075688772 * ldexp(root_half_size, -d_s)) <= soft_guard;
}

// =============================================================================
// 6b. GPU Top-Down Breadth-First Dual-Tree Traversal (DTT) + CSR Builder
// =============================================================================

// One breadth-first level of top-down DTT. All 32 lanes test `(tgt, src)` pairs in
// parallel and warp-aggregate writes into `next_q`, `m2l_pairs`, and `p2p_pairs`.
extern "C" __global__ void fmm_dtt_step(
    const FmmNodeMacF32* __restrict__ node_mac_f32,
    const FmmNodeMac* __restrict__ node_mac,
    const FmmNodeTopo* __restrict__ node_topo,
    const Int2* __restrict__ cur_q,
    int q_len,
    Int2* __restrict__ next_q,
    Int2* __restrict__ m2l_pairs,
    Int2* __restrict__ p2p_pairs,
    int* __restrict__ m2l_counts,
    int* __restrict__ p2p_counts,
    int* __restrict__ counters,   // [0] = next_q_len, [1] = m2l_total, [2] = p2p_total
    double theta,
    double soft_guard,
    double root_half_size
) {
    int idx = blockIdx.x * FMM_DTT_BLOCK_SIZE + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool valid = (idx < q_len);

    int tgt = 0, src = 0;
    bool emit_m2l = false;
    bool emit_p2p = false;
    bool split_src = false;
    int parent = 0;
    int p_sub_end = 0;
    int n_ch = 0;

    if (valid) {
        Int2 pair = cur_q[idx];
        tgt = pair.x;
        src = pair.y;

        FmmNodeTopo tt = node_topo[tgt];
        FmmNodeTopo st = node_topo[src];
        bool t_leaf = (tt.subtree_end == tgt + 1);
        bool s_leaf = (st.subtree_end == src + 1);

        FmmNodeMacF32 t_mac = node_mac_f32[tgt];
        FmmNodeMacF32 s_mac = node_mac_f32[src];
        float theta_f32 = (float)theta;
        float soft_guard_f32 = (float)soft_guard;
        float root_half_f32 = (float)root_half_size;
        float d_f32 = 0.0f;

        if (fmm_mac_fast(
                s_mac, t_mac, node_mac, src, tgt,
                theta_f32, soft_guard_f32, theta, soft_guard, d_f32
            )) {
            emit_m2l = true;
        } else if (t_leaf && s_leaf) {
            emit_p2p = true;
        } else if (t_leaf && fmm_soft_short_circuit_fast(
                       d_f32, st.depth, t_mac, node_mac, src, tgt,
                       soft_guard_f32, root_half_f32, soft_guard, root_half_size
                   )) {
            emit_p2p = true;
        } else {
            // Exact match to CPU `dtt_subtree`: split the larger cell; tie-break by splitting target.
            split_src = !s_leaf && (t_leaf || st.depth < tt.depth);
            parent = split_src ? src : tgt;
            p_sub_end = split_src ? st.subtree_end : tt.subtree_end;
            for (int c = parent + 1; c < p_sub_end; c = node_topo[c].subtree_end) {
                n_ch++;
            }
        }
    }

    // Warp-aggregated M2L append
    unsigned int m_mask = __ballot_sync(0xffffffffu, emit_m2l);
    if (m_mask != 0u) {
        int m_base = 0;
        if (lane == 0) {
            m_base = atomicAdd(&counters[1], __popc(m_mask));
        }
        m_base = __shfl_sync(0xffffffffu, m_base, 0);
        if (emit_m2l) {
            int pos = m_base + __popc(m_mask & ((1u << lane) - 1u));
            m2l_pairs[pos] = Int2{tgt, src};
            atomicAdd(&m2l_counts[tgt], 1);
        }
    }

    // Warp-aggregated P2P append
    unsigned int p_mask = __ballot_sync(0xffffffffu, emit_p2p);
    if (p_mask != 0u) {
        int p_base = 0;
        if (lane == 0) {
            p_base = atomicAdd(&counters[2], __popc(p_mask));
        }
        p_base = __shfl_sync(0xffffffffu, p_base, 0);
        if (emit_p2p) {
            int pos = p_base + __popc(p_mask & ((1u << lane) - 1u));
            p2p_pairs[pos] = Int2{tgt, src};
            atomicAdd(&p2p_counts[tgt], 1);
        }
    }

    // Warp-aggregated next-level queue append via warp prefix sum of child counts.
    int scan = n_ch;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += up;
    }
    int warp_q_total = __shfl_sync(0xffffffffu, scan, 31);
    if (warp_q_total > 0) {
        int q_base = 0;
        if (lane == 0) {
            q_base = atomicAdd(&counters[0], warp_q_total);
        }
        q_base = __shfl_sync(0xffffffffu, q_base, 0);
        if (n_ch > 0) {
            int off = q_base + (scan - n_ch);
            for (int c = parent + 1; c < p_sub_end; c = node_topo[c].subtree_end) {
                next_q[off++] = split_src ? Int2{tgt, c} : Int2{c, src};
            }
        }
    }
}

// Block-level exclusive prefix sum (256 threads = 8 warps per block).
extern "C" __global__ void fmm_scan_blocks(
    const int* __restrict__ in,
    int* __restrict__ out,
    int* __restrict__ block_sums,
    int n,
    int write_total
) {
    __shared__ int s_warp_sums[8];
    __shared__ int s_warp_excl[8];

    int gid = blockIdx.x * FMM_SCAN_BLOCK_SIZE + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int val = (gid < n) ? in[gid] : 0;
    int scan = val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += up;
    }
    int excl = scan - val;

    if (lane == 31) {
        s_warp_sums[warp_id] = scan;
    }
    __syncthreads();

    if (warp_id == 0) {
        int ws = (lane < 8) ? s_warp_sums[lane] : 0;
        int wscan = ws;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int up = __shfl_up_sync(0xffffffffu, wscan, d);
            if (lane >= d) wscan += up;
        }
        if (lane < 8) {
            s_warp_excl[lane] = wscan - ws;
        }
        if (lane == 7 && block_sums != nullptr) {
            block_sums[blockIdx.x] = wscan;
        }
    }
    __syncthreads();

    if (gid < n) {
        out[gid] = excl + s_warp_excl[warp_id];
    }
    if (gid == 0 && write_total >= 0) {
        out[n] = write_total;
    }
}

extern "C" __global__ void fmm_scan_add(
    int* __restrict__ out,
    const int* __restrict__ block_offsets,
    int n,
    int write_total
) {
    int gid = blockIdx.x * FMM_SCAN_BLOCK_SIZE + threadIdx.x;
    if (gid < n) {
        out[gid] += block_offsets[blockIdx.x];
    }
    if (gid == 0 && write_total >= 0) {
        out[n] = write_total;
    }
}

extern "C" __global__ void fmm_scatter_m2l_csr(
    const Int2* __restrict__ pairs,
    int count,
    int* __restrict__ cursor,
    int* __restrict__ m2l_src
) {
    int idx = blockIdx.x * FMM_DTT_BLOCK_SIZE + threadIdx.x;
    if (idx >= count) return;
    Int2 p = pairs[idx];
    int pos = atomicAdd(&cursor[p.x], 1);
    m2l_src[pos] = p.y;
}

extern "C" __global__ void fmm_scatter_p2p_csr(
    const Int2* __restrict__ pairs,
    int count,
    const FmmNodeTopo* __restrict__ node_topo,
    int* __restrict__ cursor,
    Int2* __restrict__ p2p_ranges
) {
    int idx = blockIdx.x * FMM_DTT_BLOCK_SIZE + threadIdx.x;
    if (idx >= count) return;
    Int2 p = pairs[idx];
    FmmNodeTopo st = node_topo[p.y];
    int pos = atomicAdd(&cursor[p.x], 1);
    p2p_ranges[pos] = Int2{st.start, st.end};
}

// Warp-parallel evaluation of scaled regular solid harmonics R_n^m(rx, ry, rz) for 0 <= m <= n <= p.
// Writes half-triangular storage into `w_re[0..nc]` and `w_im[0..nc]`.
template <typename T>
__device__ __forceinline__ void eval_regular_warp(
    T rx, T ry, T rz,
    int p,
    int lane,
    T* w_re,
    T* w_im
) {
    T r2 = scalar_sqr(rx) + scalar_sqr(ry) + scalar_sqr(rz);

    if (lane == 0) {
        T pr = T(1.0f), pi = T(0.0f);
        w_re[0] = pr;
        w_im[0] = pi;
        for (int m = 1; m <= p; ++m) {
            T inv_2m = scalar_rcp_int<T>(2 * m);
            T nr = (pr * rx - pi * ry) * inv_2m;
            T ni = (pr * ry + pi * rx) * inv_2m;
            pr = nr;
            pi = ni;
            int diag = h_idx(m, m);
            w_re[diag] = pr;
            w_im[diag] = pi;
        }
    }
    __syncwarp();

    if (lane <= p) {
        int m = lane;
        int diag = h_idx(m, m);
        T p2r = w_re[diag];
        T p2i = w_im[diag];
        if (m + 1 <= p) {
            T p1r = p2r * rz;
            T p1i = p2i * rz;
            int idx1 = h_idx(m + 1, m);
            w_re[idx1] = p1r;
            w_im[idx1] = p1i;
            for (int n = m + 2; n <= p; ++n) {
                T inv_d = scalar_rcp_int<T>(n * n - m * m);
                T c1 = rz * (float)(2 * n - 1);
                T cr = (p1r * c1 - p2r * r2) * inv_d;
                T ci = (p1i * c1 - p2i * r2) * inv_d;
                int idx = h_idx(n, m);
                w_re[idx] = cr;
                w_im[idx] = ci;
                p2r = p1r;
                p2i = p1i;
                p1r = cr;
                p1i = ci;
            }
        }
    }
    __syncwarp();
}

// Warp-parallel evaluation + full (-n..=n) unpack of R_n^m into `wf_re[0..nf]`, `wf_im[0..nf]`.
template <typename T>
__device__ __forceinline__ void eval_regular_full_warp(
    T rx, T ry, T rz,
    int p,
    int nc,
    int lane,
    T* w_re,
    T* w_im,
    T* wf_re,
    T* wf_im
) {
    eval_regular_warp(rx, ry, rz, p, lane, w_re, w_im);
    for (int tid = lane; tid < nc; tid += 32) {
        int n = 0, m = 0;
        decode_lq(tid, &n, &m);
        int row = n * n;
        T cr = w_re[tid], ci = w_im[tid];
        wf_re[row + n + m] = cr;
        wf_im[row + n + m] = ci;
        if (m > 0) {
            // R_n^{-m} = (-1)^m conj(R_n^m)
            if (m & 1) {
                wf_re[row + n - m] = -cr;
                wf_im[row + n - m] = ci;
            } else {
                wf_re[row + n - m] = cr;
                wf_im[row + n - m] = -ci;
            }
        }
    }
    __syncwarp();
}

// =============================================================================
// 7. GPU FMM P2M (Leaves) & M2M (Bottom-Up Levels) Kernels
// =============================================================================

template <typename T, int MAX_SLOTS>
__device__ __forceinline__ void fmm_p2m_impl(
    const Body4<T>* __restrict__ bodies,
    const Body4<T>* __restrict__ node_geom,   // (cx, cy, cz, half_size)
    const FmmNodeTopo* __restrict__ node_topo,
    const int* __restrict__ leaves,
    Complex2<T>* __restrict__ m_full,
    int num_leaves,
    int p
) {
    extern __shared__ unsigned char smem_raw[];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int leaf_idx = blockIdx.x * FMM_WARPS_PER_BLOCK + warp_id;
    if (leaf_idx >= num_leaves) return;

    int nid = leaves[leaf_idx];
    int nc = ((p + 1) * (p + 2)) / 2;
    int nf = (p + 1) * (p + 1);

    T* smem = reinterpret_cast<T*>(smem_raw);
    T* w_re = smem + (warp_id * 2) * nc;
    T* w_im = w_re + nc;

    Body4<T> geom = node_geom[nid];
    FmmNodeTopo topo = node_topo[nid];
    T inv_h = scalar_rcp(geom.m);

    int n_arr[MAX_SLOTS], m_arr[MAX_SLOTS];
    T acc_re[MAX_SLOTS], acc_im[MAX_SLOTS];
    int n_modes = 0;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        int tid = lane + slot * 32;
        if (tid < nc) {
            decode_lq(tid, &n_arr[slot], &m_arr[slot]);
            acc_re[slot] = T(0.0f);
            acc_im[slot] = T(0.0f);
            n_modes = slot + 1;
        }
    }

    for (int i = topo.start; i < topo.end; ++i) {
        Body4<T> b = bodies[i];
        T rx = (b.x - geom.x) * inv_h;
        T ry = (b.y - geom.y) * inv_h;
        T rz = (b.z - geom.z) * inv_h;
        eval_regular_warp(rx, ry, rz, p, lane, w_re, w_im);

        #pragma unroll
        for (int slot = 0; slot < MAX_SLOTS; ++slot) {
            if (slot >= n_modes) break;
            int tid = lane + slot * 32;
            fma_acc(acc_re[slot], w_re[tid], b.m);
            fma_acc(acc_im[slot], w_im[tid], b.m);
        }
        __syncwarp();
    }

    // Write directly unpacked (-n..=n) full multipoles for branchless M2M & M2L.
    long long base = (long long)nid * nf;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        if (slot >= n_modes) break;
        int n = n_arr[slot];
        int m = m_arr[slot];
        int row = n * n;
        T cr = acc_re[slot], ci = acc_im[slot];
        m_full[base + row + n + m] = Complex2<T>{cr, ci};
        if (m > 0) {
            if (m & 1) {
                m_full[base + row + n - m] = Complex2<T>{-cr, ci};
            } else {
                m_full[base + row + n - m] = Complex2<T>{cr, -ci};
            }
        }
    }
}

template <typename T, int MAX_SLOTS>
__device__ __forceinline__ void fmm_m2m_level_impl(
    const Body4<T>* __restrict__ node_geom,
    const FmmNodeTopo* __restrict__ node_topo,
    const int* __restrict__ level_nodes,
    Complex2<T>* __restrict__ m_full,
    int level_start,
    int level_count,
    int p
) {
    extern __shared__ unsigned char smem_raw[];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int local_idx = blockIdx.x * FMM_WARPS_PER_BLOCK + warp_id;
    if (local_idx >= level_count) return;

    int v = level_nodes[level_start + local_idx];
    int nc = ((p + 1) * (p + 2)) / 2;
    int nf = (p + 1) * (p + 1);
    int stride = 2 * (nc + nf);

    T* smem = reinterpret_cast<T*>(smem_raw);
    T* w_re = smem + warp_id * stride;
    T* w_im = w_re + nc;
    T* wf_re = w_im + nc;
    T* wf_im = wf_re + nf;

    Body4<T> vgeom = node_geom[v];
    FmmNodeTopo vtopo = node_topo[v];
    T inv_hv = scalar_rcp(vgeom.m);

    int n_arr[MAX_SLOTS], m_arr[MAX_SLOTS];
    T acc_re[MAX_SLOTS], acc_im[MAX_SLOTS];
    int n_modes = 0;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        int tid = lane + slot * 32;
        if (tid < nc) {
            decode_lq(tid, &n_arr[slot], &m_arr[slot]);
            acc_re[slot] = T(0.0f);
            acc_im[slot] = T(0.0f);
            n_modes = slot + 1;
        }
    }

    // Iterate direct children of `v` via DFS pre-order subtree_end links (no children array needed).
    for (int c = v + 1; c < vtopo.subtree_end; c = node_topo[c].subtree_end) {
        Body4<T> cgeom = node_geom[c];
        T dx = (cgeom.x - vgeom.x) * inv_hv;
        T dy = (cgeom.y - vgeom.y) * inv_hv;
        T dz = (cgeom.z - vgeom.z) * inv_hv;
        eval_regular_full_warp(dx, dy, dz, p, nc, lane, w_re, w_im, wf_re, wf_im);

        long long c_base = (long long)c * nf;
        #pragma unroll
        for (int slot = 0; slot < MAX_SLOTS; ++slot) {
            if (slot >= n_modes) break;
            int n = n_arr[slot];
            int m = m_arr[slot];
            float pow_half = 1.0f;
            for (int k = 0; k <= n; ++k) {
                int rem = n - k;
                int l_min = (-k > m - rem) ? -k : (m - rem);
                int l_max = (k < m + rem) ? k : (m + rem);
                long long mc_row = c_base + k * k + k;
                int r_row = rem * rem + rem;
                T row_re = T(0.0f), row_im = T(0.0f);
                for (int l = l_min; l <= l_max; ++l) {
                    Complex2<T> mc = m_full[mc_row + l];
                    int ridx = r_row + (m - l);
                    T rr = wf_re[ridx], ri = wf_im[ridx];
                    fma_acc(row_re, mc.re, rr);
                    fnma_acc(row_re, mc.im, ri);
                    fma_acc(row_im, mc.re, ri);
                    fma_acc(row_im, mc.im, rr);
                }
                acc_re[slot] += row_re * pow_half;
                acc_im[slot] += row_im * pow_half;
                pow_half *= 0.5f;
            }
        }
        __syncwarp();
    }

    long long v_base = (long long)v * nf;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        if (slot >= n_modes) break;
        int n = n_arr[slot];
        int m = m_arr[slot];
        int row = n * n;
        T cr = acc_re[slot], ci = acc_im[slot];
        m_full[v_base + row + n + m] = Complex2<T>{cr, ci};
        if (m > 0) {
            if (m & 1) {
                m_full[v_base + row + n - m] = Complex2<T>{-cr, ci};
            } else {
                m_full[v_base + row + n - m] = Complex2<T>{cr, -ci};
            }
        }
    }
}

// =============================================================================
// 8. GPU FMM Far-Field M2L Kernel (GPU-Built CSR, 1 Warp / Target Node)
// =============================================================================

template <typename T, int MAX_SLOTS>
__device__ __forceinline__ void fmm_m2l_csr_impl(
    const Body4<T>* __restrict__ node_geom,   // (cx, cy, cz, half_size)
    const int* __restrict__ target_order,
    const int* __restrict__ m2l_offsets,
    const int* __restrict__ m2l_src,
    const Complex2<T>* __restrict__ m_full,
    Complex2<T>* __restrict__ l_half,
    int num_nodes,
    int p
) {
    extern __shared__ unsigned char smem_raw[];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ord_idx = blockIdx.x * M2L_WARPS_PER_BLOCK + warp_id;
    if (ord_idx >= num_nodes) return;

    int tgt = target_order[ord_idx];
    int nc = ((p + 1) * (p + 2)) / 2;
    int nf = (p + 1) * (p + 1);
    int deg2 = 2 * p;
    int nfull = (deg2 + 1) * (deg2 + 1);

    int begin = m2l_offsets[tgt];
    int end = m2l_offsets[tgt + 1];

    if (begin == end) {
        long long out_base = (long long)tgt * nc;
        #pragma unroll
        for (int slot = 0; slot < MAX_SLOTS; ++slot) {
            int tid = lane + slot * 32;
            if (tid < nc) {
                l_half[out_base + tid] = Complex2<T>{T(0.0f), T(0.0f)};
            }
        }
        return;
    }

    T* smem = reinterpret_cast<T*>(smem_raw);
    T* w_re = smem + (warp_id * 2) * nfull;
    T* w_im = w_re + nfull;

    Body4<T> tgeom = node_geom[tgt];
    T tx = tgeom.x, ty = tgeom.y, tz = tgeom.z, h_t = tgeom.m;

    int l_arr[MAX_SLOTS], q_arr[MAX_SLOTS];
    float sign_arr[MAX_SLOTS];
    T acc_re[MAX_SLOTS], acc_im[MAX_SLOTS];
    int n_modes = 0;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        int tid = lane + slot * 32;
        if (tid < nc) {
            decode_lq(tid, &l_arr[slot], &q_arr[slot]);
            sign_arr[slot] = (l_arr[slot] & 1) ? -1.0f : 1.0f;
            acc_re[slot] = T(0.0f);
            acc_im[slot] = T(0.0f);
            n_modes = slot + 1;
        }
    }

    for (int e = begin; e < end; ++e) {
        int src = m2l_src[e];

        T uz = T(0.0f), inv_d = T(0.0f), a_src = T(0.0f), a_tgt = T(0.0f);
        if (lane == 0) {
            Body4<T> sgeom = node_geom[src];
            T yx = tx - sgeom.x;
            T yy = ty - sgeom.y;
            T yz = tz - sgeom.z;
            T r2 = scalar_sqr(yx) + scalar_sqr(yy) + scalar_sqr(yz);
            inv_d = scalar_rsqrt(r2);
            T ux = yx * inv_d;
            T uy = yy * inv_d;
            uz = yz * inv_d;
            // Disjoint octree cells guarantee d >= h_s + h_t, so a_src < 1 and a_tgt < 1 always!
            a_src = sgeom.m * inv_d;
            a_tgt = h_t * inv_d;

            T pr = T(1.0f), pi = T(0.0f);
            w_re[0] = pr;
            w_im[0] = pi;
            for (int m = 1; m <= deg2; ++m) {
                float f = (float)(2 * m - 1);
                T nr = (pr * ux - pi * uy) * f;
                T ni = (pr * uy + pi * ux) * f;
                pr = nr;
                pi = ni;
                int diag = m * m + 2 * m;
                w_re[diag] = pr;
                w_im[diag] = pi;
            }
        }
        uz = shfl_val(0xffffffffu, uz, 0);
        inv_d = shfl_val(0xffffffffu, inv_d, 0);
        a_src = shfl_val(0xffffffffu, a_src, 0);
        a_tgt = shfl_val(0xffffffffu, a_tgt, 0);
        __syncwarp();

        if (lane <= deg2) {
            int m = lane;
            int diag = m * m + 2 * m;
            T p2r = w_re[diag];
            T p2i = w_im[diag];

            w_re[diag] = p2r;
            w_im[diag] = -p2i;
            if (m > 0) {
                int neg = m * m;
                if (m & 1) {
                    w_re[neg] = -p2r;
                    w_im[neg] = -p2i;
                } else {
                    w_re[neg] = p2r;
                    w_im[neg] = p2i;
                }
            }

            if (m + 1 <= deg2) {
                T c = uz * (float)(2 * m + 1);
                T p1r = p2r * c;
                T p1i = p2i * c;
                int row1 = (m + 1) * (m + 1);
                w_re[row1 + (m + 1) + m] = p1r;
                w_im[row1 + (m + 1) + m] = -p1i;
                if (m > 0) {
                    int neg = row1 + 1;
                    if (m & 1) {
                        w_re[neg] = -p1r;
                        w_im[neg] = -p1i;
                    } else {
                        w_re[neg] = p1r;
                        w_im[neg] = p1i;
                    }
                }

                for (int n = m + 2; n <= deg2; ++n) {
                    T c1 = uz * (float)(2 * n - 1);
                    float c2 = (float)((n - 1) * (n - 1) - m * m);
                    T cr = p1r * c1 - p2r * c2;
                    T ci = p1i * c1 - p2i * c2;
                    int row = n * n;
                    w_re[row + n + m] = cr;
                    w_im[row + n + m] = -ci;
                    if (m > 0) {
                        int neg = row + n - m;
                        if (m & 1) {
                            w_re[neg] = -cr;
                            w_im[neg] = -ci;
                        } else {
                            w_re[neg] = cr;
                            w_im[neg] = ci;
                        }
                    }
                    p2r = p1r;
                    p2i = p1i;
                    p1r = cr;
                    p1i = ci;
                }
            }
        }
        __syncwarp();

        long long m_base = (long long)src * nf;

        #pragma unroll
        for (int slot = 0; slot < MAX_SLOTS; ++slot) {
            if (slot >= n_modes) break;
            int l = l_arr[slot];
            int q = q_arr[slot];

            T pow_t = T(1.0f);
            for (int k = 0; k < l; ++k) {
                pow_t = pow_t * a_tgt;
            }
            T scale_l = inv_d * pow_t;

            T pow_s = T(1.0f);
            T sum_re = T(0.0f), sum_im = T(0.0f);

            for (int n = 0; n <= p; ++n) {
                int nl = n + l;
                int width = 2 * n + 1;
                long long m_row = m_base + n * n;
                int irr_row = nl * nl + l + q;
                T row_re = T(0.0f), row_im = T(0.0f);
                for (int idx = 0; idx < width; ++idx) {
                    Complex2<T> a = m_full[m_row + idx];
                    T br = w_re[irr_row + idx];
                    T bi = w_im[irr_row + idx];
                    fma_acc(row_re, a.re, br);
                    fnma_acc(row_re, a.im, bi);
                    fma_acc(row_im, a.re, bi);
                    fma_acc(row_im, a.im, br);
                }
                fma_acc(sum_re, row_re, pow_s);
                fma_acc(sum_im, row_im, pow_s);
                if (n < p) {
                    pow_s = pow_s * a_src;
                }
            }
            fma_acc(acc_re[slot], sum_re, scale_l);
            fma_acc(acc_im[slot], sum_im, scale_l);
        }
        __syncwarp();
    }

    long long out_base = (long long)tgt * nc;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        if (slot >= n_modes) break;
        int tid = lane + slot * 32;
        l_half[out_base + tid] = Complex2<T>{acc_re[slot] * sign_arr[slot], acc_im[slot] * sign_arr[slot]};
    }
}

// =============================================================================
// 9. GPU FMM Downward L2L (Top-Down Levels) & P2P (Rope DTT) & L2P+Scatter Kernels
// =============================================================================

template <typename T, int MAX_SLOTS>
__device__ __forceinline__ void fmm_l2l_level_impl(
    const Body4<T>* __restrict__ node_geom,
    const FmmNodeTopo* __restrict__ node_topo,
    const int* __restrict__ level_nodes,
    Complex2<T>* __restrict__ l_half,
    int level_start,
    int level_count,
    int p
) {
    extern __shared__ unsigned char smem_raw[];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int local_idx = blockIdx.x * FMM_WARPS_PER_BLOCK + warp_id;
    if (local_idx >= level_count) return;

    int v = level_nodes[level_start + local_idx];
    int nc = ((p + 1) * (p + 2)) / 2;
    int nf = (p + 1) * (p + 1);
    int stride = 2 * (nc + 2 * nf);

    T* smem = reinterpret_cast<T*>(smem_raw);
    T* w_re = smem + warp_id * stride;
    T* w_im = w_re + nc;
    T* wf_re = w_im + nc;
    T* wf_im = wf_re + nf;
    T* lp_re = wf_im + nf;
    T* lp_im = lp_re + nf;

    // Unpack parent local expansion ONCE into shared full (-n..=n) layout.
    long long v_base = (long long)v * nc;
    for (int tid = lane; tid < nc; tid += 32) {
        int n = 0, m = 0;
        decode_lq(tid, &n, &m);
        int row = n * n;
        Complex2<T> lv = l_half[v_base + tid];
        lp_re[row + n + m] = lv.re;
        lp_im[row + n + m] = lv.im;
        if (m > 0) {
            if (m & 1) {
                lp_re[row + n - m] = -lv.re;
                lp_im[row + n - m] = lv.im;
            } else {
                lp_re[row + n - m] = lv.re;
                lp_im[row + n - m] = -lv.im;
            }
        }
    }
    __syncwarp();

    Body4<T> vgeom = node_geom[v];
    FmmNodeTopo vtopo = node_topo[v];
    T inv_hv = scalar_rcp(vgeom.m);

    int l_arr[MAX_SLOTS], q_arr[MAX_SLOTS];
    float pow_half_arr[MAX_SLOTS];
    int n_modes = 0;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        int tid = lane + slot * 32;
        if (tid < nc) {
            decode_lq(tid, &l_arr[slot], &q_arr[slot]);
            pow_half_arr[slot] = ldexpf(1.0f, -l_arr[slot]);
            n_modes = slot + 1;
        }
    }

    for (int c = v + 1; c < vtopo.subtree_end; c = node_topo[c].subtree_end) {
        Body4<T> cgeom = node_geom[c];
        T dx = (cgeom.x - vgeom.x) * inv_hv;
        T dy = (cgeom.y - vgeom.y) * inv_hv;
        T dz = (cgeom.z - vgeom.z) * inv_hv;
        eval_regular_full_warp(dx, dy, dz, p, nc, lane, w_re, w_im, wf_re, wf_im);

        long long c_base = (long long)c * nc;
        #pragma unroll
        for (int slot = 0; slot < MAX_SLOTS; ++slot) {
            if (slot >= n_modes) break;
            int tid = lane + slot * 32;
            int l = l_arr[slot];
            int q = q_arr[slot];
            T sum_re = T(0.0f), sum_im = T(0.0f);
            for (int n = l; n <= p; ++n) {
                int diff = n - l;
                int m_min = (-n > q - diff) ? -n : (q - diff);
                int m_max = (n < q + diff) ? n : (q + diff);
                int lp_row = n * n + n;
                int r_row = diff * diff + diff;
                for (int m = m_min; m <= m_max; ++m) {
                    T lr = lp_re[lp_row + m], li = lp_im[lp_row + m];
                    int ridx = r_row + (m - q);
                    T rr = wf_re[ridx], ri = wf_im[ridx];
                    fma_acc(sum_re, lr, rr);
                    fnma_acc(sum_re, li, ri);
                    fma_acc(sum_im, lr, ri);
                    fma_acc(sum_im, li, rr);
                }
            }
            Complex2<T> prev = l_half[c_base + tid];
            prev.re += sum_re * pow_half_arr[slot];
            prev.im += sum_im * pow_half_arr[slot];
            l_half[c_base + tid] = prev;
        }
        __syncwarp();
    }
}

template <typename T>
__device__ __forceinline__ void fmm_p2p_csr_impl(
    const Body4<T>* __restrict__ bodies,
    const P2pTile* __restrict__ tiles,
    const int* __restrict__ p2p_offsets,
    const Int2* __restrict__ p2p_ranges,
    Out4<T>* __restrict__ p2p_out,
    int num_tiles,
    T eps2
) {
    int tid_tile = blockIdx.x;
    if (tid_tile >= num_tiles) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    P2pTile tile = tiles[tid_tile];
    int tgt = tile.leaf_nid;
    int tile_len = tile.end - tile.start;
    bool two_targets = (tile_len > 32);

    int i0 = tile.start + lane;
    int i1 = tile.start + 32 + lane;
    bool active0 = (i0 < tile.end);
    bool active1 = (i1 < tile.end);

    Body4<T> me0 = active0 ? bodies[i0] : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
    Body4<T> me1 = active1 ? bodies[i1] : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
    T xi0 = me0.x, yi0 = me0.y, zi0 = me0.z;
    T xi1 = me1.x, yi1 = me1.y, zi1 = me1.z;
    T ax0 = T(0.0f), ay0 = T(0.0f), az0 = T(0.0f), pot0 = T(0.0f);
    T ax1 = T(0.0f), ay1 = T(0.0f), az1 = T(0.0f), pot1 = T(0.0f);

    int begin = p2p_offsets[tgt];
    int end = p2p_offsets[tgt + 1];

    // Zero barriers inside the loop: all 4 warps cooperatively stream through CSR ranges.
    int chunk_idx = 0;
    for (int e = begin; e < end; ++e) {
        Int2 rng = p2p_ranges[e];
        int s0 = rng.x;
        int s1 = rng.y;
        int len = s1 - s0;
        int n_chunks = (len + 31) >> 5;
        int first_c = (warp_id - (chunk_idx & 3)) & 3;

        for (int c = first_c; c < n_chunks; c += P2P_WARPS_PER_BLOCK) {
            int base = s0 + (c << 5);
            int j_load = base + lane;
            Body4<T> sb = (j_load < s1)
                ? bodies[j_load]
                : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
            int count = s1 - base;
            if (count > 32) count = 32;

            bool self_chunk = (tile.start < base + count) && (base < tile.end);
            if (two_targets) {
                if (!self_chunk && count == 32) {
                    #pragma unroll 4
                    for (int k = 0; k < 32; ++k) {
                        T bx = shfl_val(0xffffffffu, sb.x, k);
                        T by = shfl_val(0xffffffffu, sb.y, k);
                        T bz = shfl_val(0xffffffffu, sb.z, k);
                        T bm = shfl_val(0xffffffffu, sb.m, k);
                        accumulate_pair(xi0, yi0, zi0, bx, by, bz, bm, eps2, ax0, ay0, az0, pot0);
                        if (active1) {
                            accumulate_pair(xi1, yi1, zi1, bx, by, bz, bm, eps2, ax1, ay1, az1, pot1);
                        }
                    }
                } else {
                    for (int k = 0; k < count; ++k) {
                        T bx = shfl_val(0xffffffffu, sb.x, k);
                        T by = shfl_val(0xffffffffu, sb.y, k);
                        T bz = shfl_val(0xffffffffu, sb.z, k);
                        T bm = shfl_val(0xffffffffu, sb.m, k);
                        int j = base + k;
                        if (!self_chunk || j != i0) {
                            accumulate_pair(xi0, yi0, zi0, bx, by, bz, bm, eps2, ax0, ay0, az0, pot0);
                        }
                        if (active1 && (!self_chunk || j != i1)) {
                            accumulate_pair(xi1, yi1, zi1, bx, by, bz, bm, eps2, ax1, ay1, az1, pot1);
                        }
                    }
                }
            } else {
                if (!self_chunk && count == 32) {
                    #pragma unroll 4
                    for (int k = 0; k < 32; ++k) {
                        T bx = shfl_val(0xffffffffu, sb.x, k);
                        T by = shfl_val(0xffffffffu, sb.y, k);
                        T bz = shfl_val(0xffffffffu, sb.z, k);
                        T bm = shfl_val(0xffffffffu, sb.m, k);
                        if (active0) {
                            accumulate_pair(xi0, yi0, zi0, bx, by, bz, bm, eps2, ax0, ay0, az0, pot0);
                        }
                    }
                } else {
                    for (int k = 0; k < count; ++k) {
                        T bx = shfl_val(0xffffffffu, sb.x, k);
                        T by = shfl_val(0xffffffffu, sb.y, k);
                        T bz = shfl_val(0xffffffffu, sb.z, k);
                        T bm = shfl_val(0xffffffffu, sb.m, k);
                        if (active0 && (!self_chunk || (base + k != i0))) {
                            accumulate_pair(xi0, yi0, zi0, bx, by, bz, bm, eps2, ax0, ay0, az0, pot0);
                        }
                    }
                }
            }
        }
        chunk_idx += n_chunks;
    }

    __shared__ Out4<T> s_red[P2P_WARPS_PER_BLOCK - 1][32];
    if (warp_id > 0) {
        s_red[warp_id - 1][lane] = Out4<T>{ax0, ay0, az0, pot0};
    }
    __syncthreads();

    if (warp_id == 0 && active0) {
        #pragma unroll
        for (int w = 0; w < P2P_WARPS_PER_BLOCK - 1; ++w) {
            Out4<T> r = s_red[w][lane];
            ax0 += r.ax;
            ay0 += r.ay;
            az0 += r.az;
            pot0 += r.pot;
        }
        p2p_out[i0] = Out4<T>{ax0, ay0, az0, pot0};
    }

    if (two_targets) {
        __syncthreads();
        if (warp_id > 0) {
            s_red[warp_id - 1][lane] = Out4<T>{ax1, ay1, az1, pot1};
        }
        __syncthreads();

        if (warp_id == 0 && active1) {
            #pragma unroll
            for (int w = 0; w < P2P_WARPS_PER_BLOCK - 1; ++w) {
                Out4<T> r = s_red[w][lane];
                ax1 += r.ax;
                ay1 += r.ay;
                az1 += r.az;
                pot1 += r.pot;
            }
            p2p_out[i1] = Out4<T>{ax1, ay1, az1, pot1};
        }
    }
}

template <typename T, int MAX_SLOTS>
__device__ __forceinline__ void fmm_l2p_scatter_impl(
    const Body4<T>* __restrict__ bodies,
    const Body4<T>* __restrict__ node_geom,
    const P2pTile* __restrict__ tiles,
    const Complex2<T>* __restrict__ l_half,
    const Out4<T>* __restrict__ p2p_out,
    const int* __restrict__ perm,
    Out4<T>* __restrict__ out,
    int num_tiles,
    int p,
    T g
) {
    extern __shared__ unsigned char smem_raw[];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_idx = blockIdx.x * FMM_WARPS_PER_BLOCK + warp_id;
    if (tile_idx >= num_tiles) return;

    P2pTile tile = tiles[tile_idx];
    int leaf_nid = tile.leaf_nid;
    int nc = ((p + 1) * (p + 2)) / 2;

    T* smem = reinterpret_cast<T*>(smem_raw);
    T* w_rre = smem + (warp_id * 4) * nc;
    T* w_rim = w_rre + nc;
    T* w_lre = w_rim + nc;
    T* w_lim = w_lre + nc;

    // Load leaf local expansion ONCE per 32-particle tile into shared memory.
    long long l_base = (long long)leaf_nid * nc;
    for (int tid = lane; tid < nc; tid += 32) {
        Complex2<T> lv = l_half[l_base + tid];
        w_lre[tid] = lv.re;
        w_lim[tid] = lv.im;
    }
    __syncwarp();

    Body4<T> geom = node_geom[leaf_nid];
    T inv_h = scalar_rcp(geom.m);

    int n_arr[MAX_SLOTS], m_arr[MAX_SLOTS];
    int n_modes = 0;
    #pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        int tid = lane + slot * 32;
        if (tid < nc) {
            decode_lq(tid, &n_arr[slot], &m_arr[slot]);
            n_modes = slot + 1;
        }
    }

    for (int i = tile.start; i < tile.end; ++i) {
        Body4<T> b = bodies[i];
        T bx = (b.x - geom.x) * inv_h;
        T by = (b.y - geom.y) * inv_h;
        T bz = (b.z - geom.z) * inv_h;
        eval_regular_warp(bx, by, bz, p, lane, w_rre, w_rim);

        T dphi = T(0.0f), dgx = T(0.0f), dgy = T(0.0f), dgz = T(0.0f);
        #pragma unroll
        for (int slot = 0; slot < MAX_SLOTS; ++slot) {
            if (slot >= n_modes) break;
            int tid = lane + slot * 32;
            int n = n_arr[slot];
            int m = m_arr[slot];
            T rr = w_rre[tid], ri = w_rim[tid];
            T lr = w_lre[tid], li = w_lim[tid];

            // Potential contribution: phi += sum_{n,m} R_n^m L_n^m (conjugate symmetry)
            if (m == 0) {
                fma_acc(dphi, rr, lr);
            } else {
                T pr = rr * lr - ri * li;
                dphi += pr * 2.0f;
            }

            // Gradient contribution for k = n < p, q = m (exact conjugate symmetry, half-storage only!)
            if (n < p) {
                if (m == 0) {
                    int i0 = h_idx(n + 1, 0);
                    int i1 = h_idx(n + 1, 1);
                    fma_acc(dgz, rr, w_lre[i0]);
                    fma_acc(dgx, rr, w_lre[i1]);
                    fnma_acc(dgy, rr, w_lim[i1]);
                } else {
                    int i0 = h_idx(n + 1, m);
                    int ip = h_idx(n + 1, m + 1);
                    int im = h_idx(n + 1, m - 1);
                    T gz_t = rr * w_lre[i0] - ri * w_lim[i0];
                    dgz += gz_t * 2.0f;

                    T diff_re = w_lre[ip] - w_lre[im];
                    T diff_im = w_lim[ip] - w_lim[im];
                    T sum_re = w_lre[ip] + w_lre[im];
                    T sum_im = w_lim[ip] + w_lim[im];
                    fma_acc(dgx, rr, diff_re);
                    fnma_acc(dgx, ri, diff_im);
                    fnma_acc(dgy, rr, sum_im);
                    fnma_acc(dgy, ri, sum_re);
                }
            }
        }

        // Warp-level sum reduction across all 32 lanes.
        #pragma unroll
        for (int delta = 16; delta >= 1; delta >>= 1) {
            dphi += shfl_down_val(0xffffffffu, dphi, delta);
            dgx  += shfl_down_val(0xffffffffu, dgx,  delta);
            dgy  += shfl_down_val(0xffffffffu, dgy,  delta);
            dgz  += shfl_down_val(0xffffffffu, dgz,  delta);
        }

        if (lane == 0) {
            Out4<T> near = p2p_out[i];
            T ax = g * (near.ax + dgx * inv_h);
            T ay = g * (near.ay + dgy * inv_h);
            T az = g * (near.az + dgz * inv_h);
            T pot = g * (near.pot - dphi);
            int orig = perm[i];
            out[orig] = Out4<T>{ax, ay, az, pot};
        }
        __syncwarp();
    }
}

// =============================================================================
// 10. C-Linkage Kernel Entry Points (fp64 / df32 / fp32)
// =============================================================================

#define DEFINE_DIRECT_KERNELS(SUFFIX, T)                                        \
extern "C" __global__ __launch_bounds__(DIRECT_BLOCK_SIZE, 8)                   \
void direct_##SUFFIX(                                                           \
    const Body4<T>* bodies, Out4<T>* out, int n, T g, T eps2                    \
) {                                                                             \
    direct_impl<T>(bodies, out, n, g, eps2);                                    \
}                                                                               \
extern "C" __global__ void direct_reduce_##SUFFIX(                              \
    const Out4<T>* partial, Out4<T>* out, int n, int split_k, T g               \
) {                                                                             \
    direct_reduce_impl<T>(partial, out, n, split_k, g);                         \
}

#define DEFINE_BH_KERNEL(SUFFIX, T, META_T, MAC_T)                              \
extern "C" __global__ void barnes_hut_##SUFFIX(                                 \
    const Body4<T>* bodies, const Body4<T>* node_com, const META_T* node_meta,  \
    const int* perm, Out4<T>* out,                                              \
    int n, int num_nodes, MAC_T theta2, T g, T eps2                             \
) {                                                                             \
    barnes_hut_impl<T, META_T, MAC_T>(                                          \
        bodies, node_com, node_meta, perm, out,                                 \
        n, num_nodes, theta2, g, eps2                                           \
    );                                                                          \
}

#define DEFINE_FMM_KERNELS(SUFFIX, T)                                           \
extern "C" __global__ void fmm_p2m_p6_##SUFFIX(                                 \
    const Body4<T>* bodies, const Body4<T>* node_geom,                          \
    const FmmNodeTopo* node_topo, const int* leaves,                            \
    Complex2<T>* m_full, int num_leaves, int p                                  \
) {                                                                             \
    fmm_p2m_impl<T, 1>(bodies, node_geom, node_topo, leaves, m_full, num_leaves, p); \
}                                                                               \
extern "C" __global__ void fmm_p2m_p10_##SUFFIX(                                \
    const Body4<T>* bodies, const Body4<T>* node_geom,                          \
    const FmmNodeTopo* node_topo, const int* leaves,                            \
    Complex2<T>* m_full, int num_leaves, int p                                  \
) {                                                                             \
    fmm_p2m_impl<T, 3>(bodies, node_geom, node_topo, leaves, m_full, num_leaves, p); \
}                                                                               \
extern "C" __global__ void fmm_m2m_p6_##SUFFIX(                                 \
    const Body4<T>* node_geom, const FmmNodeTopo* node_topo,                    \
    const int* level_nodes, Complex2<T>* m_full,                                \
    int level_start, int level_count, int p                                     \
) {                                                                             \
    fmm_m2m_level_impl<T, 1>(node_geom, node_topo, level_nodes, m_full, level_start, level_count, p); \
}                                                                               \
extern "C" __global__ void fmm_m2m_p10_##SUFFIX(                                \
    const Body4<T>* node_geom, const FmmNodeTopo* node_topo,                    \
    const int* level_nodes, Complex2<T>* m_full,                                \
    int level_start, int level_count, int p                                     \
) {                                                                             \
    fmm_m2m_level_impl<T, 3>(node_geom, node_topo, level_nodes, m_full, level_start, level_count, p); \
}                                                                               \
extern "C" __global__ __launch_bounds__(M2L_BLOCK_SIZE, 8)                      \
void fmm_m2l_p6_##SUFFIX(                                                       \
    const Body4<T>* node_geom, const int* target_order,                         \
    const int* m2l_offsets, const int* m2l_src,                                 \
    const Complex2<T>* m_full, Complex2<T>* l_half,                             \
    int num_nodes, int p                                                        \
) {                                                                             \
    fmm_m2l_csr_impl<T, 1>(                                                     \
        node_geom, target_order, m2l_offsets, m2l_src,                          \
        m_full, l_half, num_nodes, p                                            \
    );                                                                          \
}                                                                               \
extern "C" __global__ void fmm_m2l_p10_##SUFFIX(                                \
    const Body4<T>* node_geom, const int* target_order,                         \
    const int* m2l_offsets, const int* m2l_src,                                 \
    const Complex2<T>* m_full, Complex2<T>* l_half,                             \
    int num_nodes, int p                                                        \
) {                                                                             \
    fmm_m2l_csr_impl<T, 3>(                                                     \
        node_geom, target_order, m2l_offsets, m2l_src,                          \
        m_full, l_half, num_nodes, p                                            \
    );                                                                          \
}                                                                               \
extern "C" __global__ void fmm_l2l_p6_##SUFFIX(                                 \
    const Body4<T>* node_geom, const FmmNodeTopo* node_topo,                    \
    const int* level_nodes, Complex2<T>* l_half,                                \
    int level_start, int level_count, int p                                     \
) {                                                                             \
    fmm_l2l_level_impl<T, 1>(node_geom, node_topo, level_nodes, l_half, level_start, level_count, p); \
}                                                                               \
extern "C" __global__ void fmm_l2l_p10_##SUFFIX(                                \
    const Body4<T>* node_geom, const FmmNodeTopo* node_topo,                    \
    const int* level_nodes, Complex2<T>* l_half,                                \
    int level_start, int level_count, int p                                     \
) {                                                                             \
    fmm_l2l_level_impl<T, 3>(node_geom, node_topo, level_nodes, l_half, level_start, level_count, p); \
}                                                                               \
extern "C" __global__ __launch_bounds__(P2P_BLOCK_SIZE, 4)                      \
void fmm_p2p_##SUFFIX(                                                          \
    const Body4<T>* bodies, const P2pTile* tiles,                               \
    const int* p2p_offsets, const Int2* p2p_ranges,                             \
    Out4<T>* p2p_out, int num_tiles, T eps2                                     \
) {                                                                             \
    fmm_p2p_csr_impl<T>(                                                        \
        bodies, tiles, p2p_offsets, p2p_ranges, p2p_out, num_tiles, eps2        \
    );                                                                          \
}                                                                               \
extern "C" __global__ void fmm_l2p_p6_##SUFFIX(                                 \
    const Body4<T>* bodies, const Body4<T>* node_geom,                          \
    const P2pTile* tiles, const Complex2<T>* l_half,                            \
    const Out4<T>* p2p_out, const int* perm, Out4<T>* out,                      \
    int num_tiles, int p, T g                                                   \
) {                                                                             \
    fmm_l2p_scatter_impl<T, 1>(                                                 \
        bodies, node_geom, tiles, l_half, p2p_out, perm, out, num_tiles, p, g   \
    );                                                                          \
}                                                                               \
extern "C" __global__ void fmm_l2p_p10_##SUFFIX(                                \
    const Body4<T>* bodies, const Body4<T>* node_geom,                          \
    const P2pTile* tiles, const Complex2<T>* l_half,                            \
    const Out4<T>* p2p_out, const int* perm, Out4<T>* out,                      \
    int num_tiles, int p, T g                                                   \
) {                                                                             \
    fmm_l2p_scatter_impl<T, 3>(                                                 \
        bodies, node_geom, tiles, l_half, p2p_out, perm, out, num_tiles, p, g   \
    );                                                                          \
}

DEFINE_DIRECT_KERNELS(fp64, double)
DEFINE_DIRECT_KERNELS(df32, df32)
DEFINE_DIRECT_KERNELS(fp32, float)

DEFINE_BH_KERNEL(fp64, double, BhNodeMetaF64, double)
DEFINE_BH_KERNEL(df32, df32, BhNodeMetaF32, float)
DEFINE_BH_KERNEL(fp32, float, BhNodeMetaF32, float)

DEFINE_FMM_KERNELS(fp64, double)
DEFINE_FMM_KERNELS(df32, df32)
DEFINE_FMM_KERNELS(fp32, float)
