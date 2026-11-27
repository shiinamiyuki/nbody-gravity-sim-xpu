// =============================================================================
// Educational High-Performance N-Body Gravity CUDA Kernels
//
// Unified C++ template kernels instantiated for three precision modes:
//   - double : Native IEEE-754 fp64 (datacenter GPUs: A100/H100/B200)
//   - df32   : Double-FP32 (Dekker-Knuth double-single, ~48-bit precision via
//              pure FP32 FMA hardware — fast on consumer GPUs like RTX 5090)
//   - float  : Native fp32 (maximum throughput)
// =============================================================================

#define TILE_SIZE 256
#define BH_BLOCK_SIZE 256
#define BH_WARPS_PER_BLOCK (BH_BLOCK_SIZE / 32)
#define BH_STACK_SIZE 256
#define MAX_IRR_HALF 231  // (2 * 10 + 1) * (2 * 10 + 2) / 2
#define MAX_IRR_FULL 441  // (2 * 10 + 1)^2

// =============================================================================
// 1. Double-FP32 (df32) Type & Operator Overloads (~48-bit Emulated Precision)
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

__device__ __forceinline__ df32 operator+(df32 a, df32 b) {
    df32 s = two_sum(a.hi, b.hi);
    df32 t = two_sum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    s = quick_two_sum(s.hi, s.lo);
    s.lo = __fadd_rn(s.lo, t.lo);
    return quick_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ df32 operator-(df32 a, df32 b) {
    return a + (-b);
}

__device__ __forceinline__ df32 operator*(df32 a, df32 b) {
    df32 p = two_prod(a.hi, b.hi);
    float c = __fmaf_rn(a.hi, b.lo, __fmul_rn(a.lo, b.hi));
    return quick_two_sum(p.hi, __fadd_rn(p.lo, c));
}

__device__ __forceinline__ df32 operator*(df32 a, float b) {
    df32 p = two_prod(a.hi, b);
    float c = __fmul_rn(a.lo, b);
    return quick_two_sum(p.hi, __fadd_rn(p.lo, c));
}

__device__ __forceinline__ df32& operator+=(df32& a, df32 b) { a = a + b; return a; }
__device__ __forceinline__ df32& operator-=(df32& a, df32 b) { a = a - b; return a; }

// =============================================================================
// 2. Scalar Math Overloads (Unified Interface for float, double, df32)
// =============================================================================

__device__ __forceinline__ float  scalar_rsqrt(float x)  { return rsqrtf(x); }
__device__ __forceinline__ double scalar_rsqrt(double x) { return rsqrt(x); }
__device__ __forceinline__ df32   scalar_rsqrt(df32 x) {
    // 1 Newton-Raphson step from IEEE fp32 1/sqrt(x.hi) -> ~47-48 bits of precision.
    float y0 = __frcp_rn(__fsqrt_rn(x.hi));
    df32 y(y0);
    df32 res = df32(1.0f) - x * two_prod(y0, y0);
    return y + res * __fmul_rn(0.5f, y0);
}

__device__ __forceinline__ float  scalar_rcp(float x)  { return 1.0f / x; }
__device__ __forceinline__ double scalar_rcp(double x) { return 1.0 / x; }
__device__ __forceinline__ df32   scalar_rcp(df32 x) {
    float y0 = __frcp_rn(x.hi);
    df32 y(y0);
    return y + y * (df32(1.0f) - x * y);
}

__device__ __forceinline__ float  scalar_to_float(float x)  { return x; }
__device__ __forceinline__ float  scalar_to_float(double x) { return (float)x; }
__device__ __forceinline__ float  scalar_to_float(df32 x)   { return x.hi; }

__device__ __forceinline__ bool bh_accept(double size2, double theta2, double dist2) {
    return size2 < theta2 * dist2;
}
__device__ __forceinline__ bool bh_accept(float size2, float theta2, float dist2) {
    return size2 < theta2 * dist2;
}
__device__ __forceinline__ bool bh_accept(float size2, float theta2, df32 dist2) {
    return size2 < theta2 * dist2.hi;
}

// =============================================================================
// 3. Direct O(N^2) Shared-Memory Tiled Kernel Template
// =============================================================================

template <typename T>
__device__ __forceinline__ void direct_impl(
    const T* __restrict__ px,
    const T* __restrict__ py,
    const T* __restrict__ pz,
    const T* __restrict__ pm,
    T* __restrict__ out_ax,
    T* __restrict__ out_ay,
    T* __restrict__ out_az,
    T* __restrict__ out_pot,
    int n,
    T g,
    T eps2
) {
    __shared__ T sx[TILE_SIZE];
    __shared__ T sy[TILE_SIZE];
    __shared__ T sz[TILE_SIZE];
    __shared__ T sm[TILE_SIZE];

    int i = blockIdx.x * TILE_SIZE + threadIdx.x;
    bool active = (i < n);
    T xi = active ? px[i] : T(0.0f);
    T yi = active ? py[i] : T(0.0f);
    T zi = active ? pz[i] : T(0.0f);
    T ax = T(0.0f), ay = T(0.0f), az = T(0.0f), pot = T(0.0f);

    for (int tile = 0; tile < n; tile += TILE_SIZE) {
        int j_load = tile + threadIdx.x;
        if (j_load < n) {
            sx[threadIdx.x] = px[j_load];
            sy[threadIdx.x] = py[j_load];
            sz[threadIdx.x] = pz[j_load];
            sm[threadIdx.x] = pm[j_load];
        } else {
            sx[threadIdx.x] = T(0.0f);
            sy[threadIdx.x] = T(0.0f);
            sz[threadIdx.x] = T(0.0f);
            sm[threadIdx.x] = T(0.0f);
        }
        __syncthreads();

        int count = n - tile;
        if (count > TILE_SIZE) count = TILE_SIZE;

        if (active) {
            for (int k = 0; k < count; ++k) {
                if (tile + k == i) continue;
                T dx = sx[k] - xi;
                T dy = sy[k] - yi;
                T dz = sz[k] - zi;
                T r2 = dx * dx + dy * dy + dz * dz + eps2;
                T inv_r = scalar_rsqrt(r2);
                T m_inv_r = sm[k] * inv_r;
                T factor = m_inv_r * (inv_r * inv_r);
                ax += dx * factor;
                ay += dy * factor;
                az += dz * factor;
                pot -= m_inv_r;
            }
        }
        __syncthreads();
    }

    if (active) {
        out_ax[i] = g * ax;
        out_ay[i] = g * ay;
        out_az[i] = g * az;
        out_pot[i] = g * pot;
    }
}

// =============================================================================
// 4. Barnes-Hut O(N log N) Warp-Coherent Octree Kernel Template
// =============================================================================

template <typename T, typename MacT>
__device__ __forceinline__ void barnes_hut_impl(
    const T* __restrict__ px,
    const T* __restrict__ py,
    const T* __restrict__ pz,
    const T* __restrict__ pm,
    const T* __restrict__ com_x,
    const T* __restrict__ com_y,
    const T* __restrict__ com_z,
    const T* __restrict__ node_mass,
    const MacT* __restrict__ node_size2,
    const int* __restrict__ node_start,
    const int* __restrict__ node_end,
    const int* __restrict__ node_is_leaf,
    const int* __restrict__ node_children,
    T* __restrict__ out_ax,
    T* __restrict__ out_ay,
    T* __restrict__ out_az,
    T* __restrict__ out_pot,
    int n,
    MacT theta2,
    T g,
    T eps2
) {
    __shared__ int s_nid[BH_WARPS_PER_BLOCK][BH_STACK_SIZE];
    __shared__ unsigned int s_mask[BH_WARPS_PER_BLOCK][BH_STACK_SIZE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (i < n);
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    unsigned int lane_bit = 1u << lane;
    unsigned int active_mask = __ballot_sync(0xffffffffu, active);
    if (active_mask == 0u) return;

    T xi = active ? px[i] : T(0.0f);
    T yi = active ? py[i] : T(0.0f);
    T zi = active ? pz[i] : T(0.0f);
    T ax = T(0.0f), ay = T(0.0f), az = T(0.0f), pot = T(0.0f);

    int* w_nid = s_nid[warp_id];
    unsigned int* w_mask = s_mask[warp_id];
    int sp = 1;
    if (lane == 0) {
        w_nid[0] = 0;
        w_mask[0] = active_mask;
    }
    __syncwarp();

    while (sp > 0) {
        sp--;
        int nid = w_nid[sp];
        unsigned int mask = w_mask[sp];
        bool participating = (mask & lane_bit) != 0u;

        int start = node_start[nid];
        int end = node_end[nid];

        if (node_is_leaf[nid]) {
            if (participating) {
                for (int j = start; j < end; ++j) {
                    if (j == i) continue;
                    T dx = px[j] - xi;
                    T dy = py[j] - yi;
                    T dz = pz[j] - zi;
                    T r2 = dx * dx + dy * dy + dz * dz + eps2;
                    T inv_r = scalar_rsqrt(r2);
                    T m_inv_r = pm[j] * inv_r;
                    T factor = m_inv_r * (inv_r * inv_r);
                    ax += dx * factor;
                    ay += dy * factor;
                    az += dz * factor;
                    pot -= m_inv_r;
                }
            }
            continue;
        }

        bool need_open = false;
        if (participating) {
            if (i >= start && i < end) {
                need_open = true;
            } else {
                T dx = com_x[nid] - xi;
                T dy = com_y[nid] - yi;
                T dz = com_z[nid] - zi;
                bool accept;
                T d2;
                if (sizeof(MacT) == sizeof(double)) {
                    d2 = dx * dx + dy * dy + dz * dz;
                    accept = bh_accept(node_size2[nid], theta2, d2);
                } else {
                    float d2_approx = scalar_to_float(dx) * scalar_to_float(dx)
                                    + scalar_to_float(dy) * scalar_to_float(dy)
                                    + scalar_to_float(dz) * scalar_to_float(dz);
                    accept = ((float)node_size2[nid] < (float)theta2 * d2_approx);
                }
                if (accept) {
                    T r2 = (sizeof(MacT) == sizeof(double))
                        ? (d2 + eps2)
                        : (dx * dx + dy * dy + dz * dz + eps2);
                    T inv_r = scalar_rsqrt(r2);
                    T m_inv_r = node_mass[nid] * inv_r;
                    T factor = m_inv_r * (inv_r * inv_r);
                    ax += dx * factor;
                    ay += dy * factor;
                    az += dz * factor;
                    pot -= m_inv_r;
                } else {
                    need_open = true;
                }
            }
        }

        unsigned int child_mask = __ballot_sync(0xffffffffu, need_open);
        if (child_mask != 0u) {
            long long base = (long long)nid * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int child = node_children[base + c];
                if (child >= 0) {
                    if (lane == 0) {
                        w_nid[sp] = child;
                        w_mask[sp] = child_mask;
                    }
                    sp++;
                }
            }
            __syncwarp();
        }
    }

    if (active) {
        out_ax[i] = g * ax;
        out_ay[i] = g * ay;
        out_az[i] = g * az;
        out_pot[i] = g * pot;
    }
}

// =============================================================================
// 5. FMM Near-Field P2P Kernel Template
// =============================================================================

template <typename T>
__device__ __forceinline__ void fmm_p2p_impl(
    const T* __restrict__ px,
    const T* __restrict__ py,
    const T* __restrict__ pz,
    const T* __restrict__ pm,
    const int* __restrict__ particle_leaf_idx,
    const long long* __restrict__ p2p_offsets,
    const int* __restrict__ p2p_src_start,
    const int* __restrict__ p2p_src_end,
    T* __restrict__ out_ax,
    T* __restrict__ out_ay,
    T* __restrict__ out_az,
    T* __restrict__ out_pot,
    int n,
    T g,
    T eps2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    T xi = px[i], yi = py[i], zi = pz[i];
    T ax = T(0.0f), ay = T(0.0f), az = T(0.0f), pot = T(0.0f);

    int leaf = particle_leaf_idx[i];
    long long beg = p2p_offsets[leaf];
    long long finish = p2p_offsets[leaf + 1];

    for (long long e = beg; e < finish; ++e) {
        int s0 = p2p_src_start[e];
        int s1 = p2p_src_end[e];
        for (int j = s0; j < s1; ++j) {
            if (j == i) continue;
            T dx = px[j] - xi;
            T dy = py[j] - yi;
            T dz = pz[j] - zi;
            T r2 = dx * dx + dy * dy + dz * dz + eps2;
            T inv_r = scalar_rsqrt(r2);
            T m_inv_r = pm[j] * inv_r;
            T factor = m_inv_r * (inv_r * inv_r);
            ax += dx * factor;
            ay += dy * factor;
            az += dz * factor;
            pot -= m_inv_r;
        }
    }

    out_ax[i] = g * ax;
    out_ay[i] = g * ay;
    out_az[i] = g * az;
    out_pot[i] = g * pot;
}

// =============================================================================
// 6. FMM Far-Field 3D Solid-Harmonics M2L Kernel Template (1 Block / Target)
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

template <typename T>
__device__ __forceinline__ void fmm_m2l_impl(
    const T* __restrict__ center_x,
    const T* __restrict__ center_y,
    const T* __restrict__ center_z,
    const T* __restrict__ r_src_norm,
    const T* __restrict__ r_tgt_norm,
    const T* __restrict__ m_full_re,
    const T* __restrict__ m_full_im,
    const long long* __restrict__ m2l_offsets,
    const int* __restrict__ m2l_sources,
    T* __restrict__ l_half_re,
    T* __restrict__ l_half_im,
    int num_nodes,
    int p
) {
    int tgt = blockIdx.x;
    if (tgt >= num_nodes) return;

    int nc = ((p + 1) * (p + 2)) / 2;
    int nf = (p + 1) * (p + 1);
    int deg2 = 2 * p;
    int nhalf = ((deg2 + 1) * (deg2 + 2)) / 2;
    int tid = threadIdx.x;

    long long beg = m2l_offsets[tgt];
    long long end = m2l_offsets[tgt + 1];
    if (beg == end) {
        if (tid < nc) {
            long long out_idx = (long long)tgt * nc + tid;
            l_half_re[out_idx] = T(0.0f);
            l_half_im[out_idx] = T(0.0f);
        }
        return;
    }

    __shared__ T s_half_re[MAX_IRR_HALF];
    __shared__ T s_half_im[MAX_IRR_HALF];
    __shared__ T s_irr_re[MAX_IRR_FULL];
    __shared__ T s_irr_im[MAX_IRR_FULL];
    __shared__ T s_yz, s_inv_d, s_alpha_src, s_alpha_tgt;

    int l = 0, q = 0;
    if (tid < nc) decode_lq(tid, &l, &q);
    float sign = (l & 1) ? -1.0f : 1.0f;

    T tx = center_x[tgt], ty = center_y[tgt], tz = center_z[tgt];
    T r_t = r_tgt_norm[tgt];
    T acc_re = T(0.0f), acc_im = T(0.0f);

    for (long long e = beg; e < end; ++e) {
        int src = m2l_sources[e];
        if (tid == 0) {
            T yx = tx - center_x[src];
            T yy = ty - center_y[src];
            T yz = tz - center_z[src];
            T r2 = yx * yx + yy * yy + yz * yz;
            T inv_d = scalar_rsqrt(r2);
            T ux = yx * inv_d;
            T uy = yy * inv_d;
            T uz = yz * inv_d;

            s_yz = uz;
            s_inv_d = inv_d;
            s_alpha_src = r_src_norm[src] * inv_d;
            s_alpha_tgt = r_t * inv_d;

            // Evaluate I_m^m(u) on the unit sphere (|u| = 1) to avoid overflow/underflow.
            s_half_re[0] = T(1.0f);
            s_half_im[0] = T(0.0f);
            for (int m = 1; m <= deg2; ++m) {
                int prev = h_idx(m - 1, m - 1);
                T pr = s_half_re[prev], pi = s_half_im[prev];
                float f = (float)(2 * m - 1);
                s_half_re[h_idx(m, m)] = (pr * ux - pi * uy) * f;
                s_half_im[h_idx(m, m)] = (pr * uy + pi * ux) * f;
            }
        }
        __syncthreads();

        // Parallel vertical recurrence across degree m = 0..2p.
        if (tid <= deg2) {
            int m = tid;
            T uz = s_yz;
            if (m + 1 <= deg2) {
                int base_i = h_idx(m, m);
                T c = uz * (float)(2 * m + 1);
                s_half_re[h_idx(m + 1, m)] = s_half_re[base_i] * c;
                s_half_im[h_idx(m + 1, m)] = s_half_im[base_i] * c;
            }
            for (int n = m + 2; n <= deg2; ++n) {
                int i1 = h_idx(n - 1, m), i2 = h_idx(n - 2, m);
                T c1 = uz * (float)(2 * n - 1);
                float c2 = (float)((n - 1) * (n - 1) - m * m);
                s_half_re[h_idx(n, m)] = s_half_re[i1] * c1 - s_half_re[i2] * c2;
                s_half_im[h_idx(n, m)] = s_half_im[i1] * c1 - s_half_im[i2] * c2;
            }
        }
        __syncthreads();

        // Parallel unpack of conj(I_n^m(u)) into full (-n..=n) layout.
        for (int idx = tid; idx < nhalf; idx += blockDim.x) {
            int n = 0, m = 0;
            decode_lq(idx, &n, &m);
            int row = n * n;
            T cr = s_half_re[idx], ci = s_half_im[idx];
            s_irr_re[row + n + m] = cr;
            s_irr_im[row + n + m] = -ci;
            if (m > 0) {
                if (m & 1) {
                    s_irr_re[row + n - m] = -cr;
                    s_irr_im[row + n - m] = -ci;
                } else {
                    s_irr_re[row + n - m] = cr;
                    s_irr_im[row + n - m] = ci;
                }
            }
        }
        __syncthreads();

        if (tid < nc) {
            T inv_d = s_inv_d;
            T a_src = s_alpha_src;
            T a_tgt = s_alpha_tgt;

            T pow_t = T(1.0f);
            for (int k = 0; k < l; ++k) {
                pow_t = pow_t * a_tgt;
            }
            T scale_l = inv_d * pow_t;

            T pow_s = T(1.0f);
            T sum_re = T(0.0f), sum_im = T(0.0f);
            long long m_base = (long long)src * nf;

            for (int n = 0; n <= p; ++n) {
                int nl = n + l;
                int width = 2 * n + 1;
                long long m_row = m_base + n * n;
                int irr_row = nl * nl + l + q;
                T row_re = T(0.0f), row_im = T(0.0f);
                for (int idx = 0; idx < width; ++idx) {
                    T ar = m_full_re[m_row + idx];
                    T ai = m_full_im[m_row + idx];
                    T br = s_irr_re[irr_row + idx];
                    T bi = s_irr_im[irr_row + idx];
                    row_re += ar * br - ai * bi;
                    row_im += ar * bi + ai * br;
                }
                sum_re += row_re * pow_s;
                sum_im += row_im * pow_s;
                if (n < p) {
                    pow_s = pow_s * a_src;
                }
            }
            acc_re += sum_re * scale_l;
            acc_im += sum_im * scale_l;
        }
        __syncthreads();
    }

    if (tid < nc) {
        long long out_idx = (long long)tgt * nc + tid;
        l_half_re[out_idx] = acc_re * sign;
        l_half_im[out_idx] = acc_im * sign;
    }
}

// =============================================================================
// 7. C-Linkage Kernel Entry Points (fp64 / df32 / fp32)
// =============================================================================

#define DEFINE_DIRECT_KERNEL(SUFFIX, T)                                        \
extern "C" __global__ void direct_##SUFFIX(                                    \
    const T* px, const T* py, const T* pz, const T* pm,                        \
    T* out_ax, T* out_ay, T* out_az, T* out_pot, int n, T g, T eps2            \
) {                                                                            \
    direct_impl<T>(px, py, pz, pm, out_ax, out_ay, out_az, out_pot, n, g, eps2); \
}

#define DEFINE_BH_KERNEL(SUFFIX, T, MAC_T)                                     \
extern "C" __global__ void barnes_hut_##SUFFIX(                                \
    const T* px, const T* py, const T* pz, const T* pm,                        \
    const T* com_x, const T* com_y, const T* com_z, const T* node_mass,        \
    const MAC_T* node_size2, const int* node_start, const int* node_end,       \
    const int* node_is_leaf, const int* node_children,                         \
    T* out_ax, T* out_ay, T* out_az, T* out_pot,                               \
    int n, MAC_T theta2, T g, T eps2                                           \
) {                                                                            \
    barnes_hut_impl<T, MAC_T>(                                                 \
        px, py, pz, pm, com_x, com_y, com_z, node_mass, node_size2,            \
        node_start, node_end, node_is_leaf, node_children,                     \
        out_ax, out_ay, out_az, out_pot, n, theta2, g, eps2                    \
    );                                                                         \
}

#define DEFINE_P2P_KERNEL(SUFFIX, T)                                           \
extern "C" __global__ void fmm_p2p_##SUFFIX(                                   \
    const T* px, const T* py, const T* pz, const T* pm,                        \
    const int* particle_leaf_idx, const long long* p2p_offsets,                \
    const int* p2p_src_start, const int* p2p_src_end,                          \
    T* out_ax, T* out_ay, T* out_az, T* out_pot, int n, T g, T eps2            \
) {                                                                            \
    fmm_p2p_impl<T>(                                                           \
        px, py, pz, pm, particle_leaf_idx, p2p_offsets,                        \
        p2p_src_start, p2p_src_end, out_ax, out_ay, out_az, out_pot, n, g, eps2\
    );                                                                         \
}

#define DEFINE_M2L_KERNEL(SUFFIX, T)                                           \
extern "C" __global__ void fmm_m2l_##SUFFIX(                                   \
    const T* center_x, const T* center_y, const T* center_z,                   \
    const T* r_src_norm, const T* r_tgt_norm,                                  \
    const T* m_full_re, const T* m_full_im,                                    \
    const long long* m2l_offsets, const int* m2l_sources,                      \
    T* l_half_re, T* l_half_im, int num_nodes, int p                           \
) {                                                                            \
    fmm_m2l_impl<T>(                                                           \
        center_x, center_y, center_z, r_src_norm, r_tgt_norm,                  \
        m_full_re, m_full_im,                                                  \
        m2l_offsets, m2l_sources, l_half_re, l_half_im, num_nodes, p           \
    );                                                                         \
}

DEFINE_DIRECT_KERNEL(fp64, double)
DEFINE_DIRECT_KERNEL(df32, df32)
DEFINE_DIRECT_KERNEL(fp32, float)

DEFINE_BH_KERNEL(fp64, double, double)
DEFINE_BH_KERNEL(df32, df32, float)
DEFINE_BH_KERNEL(fp32, float, float)

DEFINE_P2P_KERNEL(fp64, double)
DEFINE_P2P_KERNEL(df32, df32)
DEFINE_P2P_KERNEL(fp32, float)

DEFINE_M2L_KERNEL(fp64, double)
DEFINE_M2L_KERNEL(df32, df32)
DEFINE_M2L_KERNEL(fp32, float)
