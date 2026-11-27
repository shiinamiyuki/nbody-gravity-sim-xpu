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

struct __align__(16) P2pTile {
    int start;
    int end;
    int leaf;
    int _pad;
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
// 6. FMM Near-Field P2P Kernel (4 Warps Collaborating per 32-Particle Leaf Tile)
// =============================================================================

template <typename T>
__device__ __forceinline__ void fmm_p2p_impl(
    const Body4<T>* __restrict__ bodies,
    const P2pTile* __restrict__ tiles,
    const long long* __restrict__ p2p_offsets,
    const int* __restrict__ p2p_src_start,
    const int* __restrict__ p2p_src_end,
    Out4<T>* __restrict__ out,
    int num_tiles,
    T g,
    T eps2
) {
    int tid_tile = blockIdx.x;
    if (tid_tile >= num_tiles) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    P2pTile tile = tiles[tid_tile];
    int i = tile.start + lane;
    bool active = (i < tile.end);

    Body4<T> me = active ? bodies[i] : Body4<T>{T(0.0f), T(0.0f), T(0.0f), T(0.0f)};
    T xi = me.x, yi = me.y, zi = me.z;
    T ax = T(0.0f), ay = T(0.0f), az = T(0.0f), pot = T(0.0f);

    long long beg = p2p_offsets[tile.leaf];
    long long finish = p2p_offsets[tile.leaf + 1];

    // 4 warps stride across 32-particle source chunks, then reduce once at the end.
    int chunk_idx = 0;
    for (long long e = beg; e < finish; ++e) {
        int s0 = p2p_src_start[e];
        int s1 = p2p_src_end[e];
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
            if (!self_chunk && count == 32) {
                #pragma unroll 4
                for (int k = 0; k < 32; ++k) {
                    T bx = shfl_val(0xffffffffu, sb.x, k);
                    T by = shfl_val(0xffffffffu, sb.y, k);
                    T bz = shfl_val(0xffffffffu, sb.z, k);
                    T bm = shfl_val(0xffffffffu, sb.m, k);
                    if (active) {
                        accumulate_pair(xi, yi, zi, bx, by, bz, bm, eps2, ax, ay, az, pot);
                    }
                }
            } else {
                for (int k = 0; k < count; ++k) {
                    T bx = shfl_val(0xffffffffu, sb.x, k);
                    T by = shfl_val(0xffffffffu, sb.y, k);
                    T bz = shfl_val(0xffffffffu, sb.z, k);
                    T bm = shfl_val(0xffffffffu, sb.m, k);
                    if (active && (!self_chunk || (base + k != i))) {
                        accumulate_pair(xi, yi, zi, bx, by, bz, bm, eps2, ax, ay, az, pot);
                    }
                }
            }
        }
        chunk_idx += n_chunks;
    }

    __shared__ Out4<T> s_red[P2P_WARPS_PER_BLOCK - 1][32];
    if (warp_id > 0) {
        s_red[warp_id - 1][lane] = Out4<T>{ax, ay, az, pot};
    }
    __syncthreads();

    if (warp_id == 0 && active) {
        #pragma unroll
        for (int w = 0; w < P2P_WARPS_PER_BLOCK - 1; ++w) {
            Out4<T> r = s_red[w][lane];
            ax += r.ax;
            ay += r.ay;
            az += r.az;
            pot += r.pot;
        }
        out[i] = Out4<T>{g * ax, g * ay, g * az, g * pot};
    }
}

// =============================================================================
// 7. FMM Far-Field 3D Solid-Harmonics M2L Kernel (1 Warp / Target, Zero __syncthreads__)
// =============================================================================

__device__ __forceinline__ void decode_lq(int tid, int* out_l, int* out_q) {
    int l = 0;
    while (((l + 1) * (l + 2)) / 2 <= tid) l++;
    *out_l = l;
    *out_q = tid - (l * (l + 1)) / 2;
}

template <typename T, int MAX_SLOTS>
__device__ __forceinline__ void fmm_m2l_impl(
    const Body4<T>* __restrict__ node_geom,   // (center_x, center_y, center_z, r_src_norm)
    const T* __restrict__ r_tgt_norm,
    const Complex2<T>* __restrict__ m_full,
    const int* __restrict__ active_tgts,
    const long long* __restrict__ m2l_offsets,
    const int* __restrict__ m2l_sources,
    T* __restrict__ l_half_re,
    T* __restrict__ l_half_im,
    int num_active,
    int p
) {
    extern __shared__ unsigned char smem_raw[];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int active_idx = blockIdx.x * M2L_WARPS_PER_BLOCK + warp_id;
    if (active_idx >= num_active) return;

    int tgt = active_tgts[active_idx];
    long long beg = m2l_offsets[tgt];
    long long end = m2l_offsets[tgt + 1];
    if (beg >= end) return;

    int nc = ((p + 1) * (p + 2)) / 2;
    int nf = (p + 1) * (p + 1);
    int deg2 = 2 * p;
    int nfull = (deg2 + 1) * (deg2 + 1);

    // Dynamic shared memory slice per warp: stores conj(I_n^m(u)) directly without s_half.
    T* smem = reinterpret_cast<T*>(smem_raw);
    T* w_re = smem + (warp_id * 2) * nfull;
    T* w_im = w_re + nfull;

    Body4<T> tgeom = node_geom[tgt];
    T tx = tgeom.x, ty = tgeom.y, tz = tgeom.z;
    T r_t = r_tgt_norm[tgt];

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

    for (long long e = beg; e < end; ++e) {
        int src = m2l_sources[e];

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
            a_src = sgeom.m * inv_d;
            a_tgt = r_t * inv_d;

            // Diagonal recurrence I_m^m(u) stored directly into full-layout (m, +m) slots.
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

        // Register-resident vertical recurrence + in-place conjugate & (-m) mirror across lanes 0..2p.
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
        l_half_re[out_base + tid] = acc_re[slot] * sign_arr[slot];
        l_half_im[out_base + tid] = acc_im[slot] * sign_arr[slot];
    }
}

// =============================================================================
// 8. C-Linkage Kernel Entry Points (fp64 / df32 / fp32)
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

#define DEFINE_P2P_KERNEL(SUFFIX, T)                                            \
extern "C" __global__ __launch_bounds__(P2P_BLOCK_SIZE, 8)                      \
void fmm_p2p_##SUFFIX(                                                          \
    const Body4<T>* bodies, const P2pTile* tiles,                               \
    const long long* p2p_offsets, const int* p2p_src_start,                     \
    const int* p2p_src_end, Out4<T>* out, int num_tiles, T g, T eps2            \
) {                                                                             \
    fmm_p2p_impl<T>(                                                            \
        bodies, tiles, p2p_offsets, p2p_src_start, p2p_src_end,                 \
        out, num_tiles, g, eps2                                                 \
    );                                                                          \
}

#define DEFINE_M2L_KERNEL(SUFFIX, T)                                            \
extern "C" __global__ __launch_bounds__(M2L_BLOCK_SIZE, 8)                      \
void fmm_m2l_p6_##SUFFIX(                                                       \
    const Body4<T>* node_geom, const T* r_tgt_norm,                             \
    const Complex2<T>* m_full,                                                  \
    const int* active_tgts, const long long* m2l_offsets,                       \
    const int* m2l_sources, T* l_half_re, T* l_half_im,                         \
    int num_active, int p                                                       \
) {                                                                             \
    fmm_m2l_impl<T, 1>(                                                         \
        node_geom, r_tgt_norm, m_full,                                          \
        active_tgts, m2l_offsets, m2l_sources, l_half_re, l_half_im,            \
        num_active, p                                                           \
    );                                                                          \
}                                                                               \
extern "C" __global__ void fmm_m2l_p10_##SUFFIX(                                \
    const Body4<T>* node_geom, const T* r_tgt_norm,                             \
    const Complex2<T>* m_full,                                                  \
    const int* active_tgts, const long long* m2l_offsets,                       \
    const int* m2l_sources, T* l_half_re, T* l_half_im,                         \
    int num_active, int p                                                       \
) {                                                                             \
    fmm_m2l_impl<T, 3>(                                                         \
        node_geom, r_tgt_norm, m_full,                                          \
        active_tgts, m2l_offsets, m2l_sources, l_half_re, l_half_im,            \
        num_active, p                                                           \
    );                                                                          \
}

DEFINE_DIRECT_KERNELS(fp64, double)
DEFINE_DIRECT_KERNELS(df32, df32)
DEFINE_DIRECT_KERNELS(fp32, float)

DEFINE_BH_KERNEL(fp64, double, BhNodeMetaF64, double)
DEFINE_BH_KERNEL(df32, df32, BhNodeMetaF32, float)
DEFINE_BH_KERNEL(fp32, float, BhNodeMetaF32, float)

DEFINE_P2P_KERNEL(fp64, double)
DEFINE_P2P_KERNEL(df32, df32)
DEFINE_P2P_KERNEL(fp32, float)

DEFINE_M2L_KERNEL(fp64, double)
DEFINE_M2L_KERNEL(df32, df32)
DEFINE_M2L_KERNEL(fp32, float)
