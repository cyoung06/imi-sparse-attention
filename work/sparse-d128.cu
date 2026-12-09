// Generalized D=128 sparse decode attention (IMI, Quest, IVF) for GQA ratios G in {4, 5, 6, 8}
// and arbitrary H_kv >= 1 KV heads per GPU. Single persistent launch per layer, CUDA-graph safe.
#include "sparse-d128.h"
#include <math.h>
#include <stdint.h>
#include <stddef.h>

namespace {

constexpr int D = 128, HD = 64, CB = 256, NC = CB * CB, PG = 16;
constexpr int FT = 256, NWARP = FT / 32, PBF = 256, MAXCHUNK = 1024, MAXUNIT = 64, NBIN = 2048;
constexpr int SMAX = 32768, NCMAX = 8192;

__host__ __device__ constexpr size_t al(size_t x) { return (x + 255) & ~size_t(255); }

struct KVF16_128 {
    const __half* p;
    int stride; // in half elements (H_kv * 128)
    __host__ __device__ KVF16_128 off(int base) const { return KVF16_128{p + (size_t)base * stride, stride}; }
    __host__ __device__ KVF16_128 head(int h) const { return KVF16_128{p + (size_t)h * D, stride}; }
    __device__ __forceinline__ float at(size_t r, int c) const { return __half2float(p[r * (size_t)stride + c]); }
    __device__ __forceinline__ void quad(size_t r, int lane, float (&o)[4]) const {
        const uint2 u = *reinterpret_cast<const uint2*>(p + r * (size_t)stride + lane * 4);
        const __half2* h = reinterpret_cast<const __half2*>(&u);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
    }
};

__device__ __forceinline__ bool VALID(const __half* mask, int c) { return __half2float(mask[c]) > -1e30f; }
__device__ __forceinline__ int ldi(const int* p) { return __ldcg(p); }
__device__ __forceinline__ float ldf(const float* p) { return __ldcg(p); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float block_red(float v, float* red, bool mx) {
    for (int o = 16; o; o >>= 1) {
        float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = mx ? fmaxf(v, u) : v + u;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = red[0];
    for (int i = 1; i < (int)(blockDim.x >> 5); ++i) v = mx ? fmaxf(v, red[i]) : v + red[i];
    __syncthreads();
    return v;
}
template <int NT>
__device__ __forceinline__ int block_scan_excl(int v, int* sm, int& total) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) sm[w] = x;
    __syncthreads();
    if (w == 0) {
        int y = lane < NT / 32 ? sm[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) y += z; }
        if (lane < NT / 32) sm[lane] = y;
    }
    __syncthreads();
    const int pre = (w ? sm[w - 1] : 0) + x - v;
    total = sm[NT / 32 - 1];
    __syncthreads();
    return pre;
}
__device__ __forceinline__ unsigned atom_add_acqrel(unsigned* p, unsigned v) {
    unsigned o; asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o;
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v; asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned okey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ int HASH_SAMP(int i, int n) {
    unsigned x = (unsigned)i * 0x9E3779B9u + 0x7F4A7C15u;
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (int)(x % (unsigned)n);
}
__device__ int find_bin(const int* hist, int k, int* sm, int* above) {
    __shared__ int s_b, s_above;
    const int tid = threadIdx.x, per = NBIN / FT, hi0 = NBIN - 1 - tid * per;
    int loc = 0;
    for (int x = 0; x < per; ++x) loc += hist[hi0 - x];
    int tot;
    const int pre = block_scan_excl<FT>(loc, sm, tot);
    if (tid == 0) { s_b = 0; s_above = tot; }
    __syncthreads();
    if (pre < k && pre + loc >= k) {
        int a = pre;
        for (int x = 0; x < per; ++x) {
            const int hb = hist[hi0 - x];
            if (a + hb >= k) { s_b = hi0 - x; s_above = a; break; }
            a += hb;
        }
    }
    __syncthreads();
    *above = s_above;
    return s_b;
}

template <int G>
__device__ __forceinline__ void dotG(const float* qsm, int lane, const float (&kk)[4], float (&s)[G]) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4 a = *reinterpret_cast<const float4*>(&qsm[g * D + lane * 4]);
        s[g] = a.x * kk[0] + a.y * kk[1] + a.z * kk[2] + a.w * kk[3];
    }
}

template <int G>
__device__ __forceinline__ void row_update2(const float* qsm, int lane,
                                            const float (&ka)[4], const float (&va)[4], float ma,
                                            const float (&kb)[4], const float (&vb)[4], float mb,
                                            float (&m)[G], float (&l)[G], float (&acc)[G][4]) {
    float sa[G], sb[G];
    dotG<G>(qsm, lane, ka, sa);
    dotG<G>(qsm, lane, kb, sb);
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int g = 0; g < G; ++g) {
            sa[g] += __shfl_xor_sync(0xffffffffu, sa[g], o);
            sb[g] += __shfl_xor_sync(0xffffffffu, sb[g], o);
        }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float xa = sa[g] + ma, xb = sb[g] + mb;
        const float mn = fmaxf(m[g], fmaxf(xa, xb));
        if (mn == -INFINITY) continue;
        const float corr = __expf(m[g] - mn), pa = __expf(xa - mn), pb = __expf(xb - mn);
        l[g] = l[g] * corr + pa + pb;
        m[g] = mn;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[g][k] = acc[g][k] * corr + pa * va[k] + pb * vb[k];
    }
}

// Common persistent header at offset 0 of every workspace (IMI, Quest, IVF)
struct CommonState {
    int n_indexed, hi, n_valid, wcut, due, n_rows;
    unsigned bar_cnt, bar_gen;
    int base, nc;
};

__device__ __forceinline__ void grid_barrier(CommonState* st, unsigned nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned g = ld_acquire(&st->bar_gen);
        if (atom_add_acqrel(&st->bar_cnt, 1u) == nb - 1) {
            st->bar_cnt = 0;
            st_release(&st->bar_gen, g + 1);
        } else {
            while (ld_acquire(&st->bar_gen) == g) {}
        }
    }
    __syncthreads();
}

template <class T> __device__ __forceinline__ T* P(void* ws, size_t o) {
    return reinterpret_cast<T*>(reinterpret_cast<char*>(ws) + o);
}

// Common offsets shared at the start of all three workspaces (supports up to G=8)
constexpr int MAXG = 8;
constexpr size_t O_CHK  = al(sizeof(CommonState));
constexpr size_t O_PM   = O_CHK  + al(2 * MAXCHUNK * 4);
constexpr size_t O_PL   = O_PM   + al(MAXG * PBF * 4);
constexpr size_t O_PACC = O_PL   + al(MAXG * PBF * 4);
constexpr size_t O_BODY = O_PACC + al((size_t)MAXG * PBF * D * 4);

// Shared online-softmax attention + combine phases across all n_units = n_seq * h_kv
template <int G, class RowGetter>
__device__ void run_attention_and_combine(void* const* wsa, int n_units, int h_kv,
                                          const float* Q, KVF16_128 K, KVF16_128 V,
                                          const __half* mask0, size_t mstride,
                                          float scale, float* out,
                                          float* smem, unsigned NB, RowGetter get_row) {
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    CommonState* st0 = reinterpret_cast<CommonState*>(wsa[0]);
    const int bps = n_units <= (int)NB ? (int)NB / n_units : 1;

    for (int u = (n_units <= (int)NB ? b / bps : b);
         u < n_units && (n_units > (int)NB || b < n_units * bps);
         u += (n_units <= (int)NB ? n_units : (int)NB)) {
        const int lb = n_units <= (int)NB ? b % bps : 0;
        const int sq = u / h_kv, h = u % h_kv;
        void* ws = wsa[u];
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        const int sbase = st->base;
        const __half* mask = mask0 + (size_t)sq * mstride + sbase;
        const KVF16_128 Ku = K.head(h).off(sbase);
        const KVF16_128 Vu = V.head(h).off(sbase);

        float* qsm = smem;
        float* mbuf = qsm + G * D;
        float* mml = mbuf + 4 * G * D;
        __syncthreads();
        for (int x = tid; x < G * D; x += FT) qsm[x] = Q[(size_t)u * G * D + x] * scale;
        __syncthreads();

        float m[G], l[G], acc[G][4];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[g][k] = 0.f;
        }

        const int nr = ldi(&st->n_rows);
        const int NWT = bps * NWARP, gw = w * bps + lb;
        const int per = (nr + NWT - 1) / NWT, r0 = min(nr, gw * per), r1 = min(nr, r0 + per);
        for (int jb = r0; jb < r1; jb += 32) {
            const int myrow = jb + lane < r1 ? get_row(ws, jb + lane) : 0;
            const int nb_ = min(32, r1 - jb);
            for (int jj = 0; jj < nb_; jj += 4) {
                const bool hb = jj + 1 < nb_, hc = jj + 2 < nb_, hd = jj + 3 < nb_;
                const int ra = __shfl_sync(0xffffffffu, myrow, jj);
                const int rb = __shfl_sync(0xffffffffu, myrow, hb ? jj + 1 : jj);
                const int rc = __shfl_sync(0xffffffffu, myrow, hc ? jj + 2 : jj);
                const int rd = __shfl_sync(0xffffffffu, myrow, hd ? jj + 3 : jj);
                float ka[4], kb[4], va[4], vb[4], kc[4], kd[4], vc[4], vd[4];
                Ku.quad(ra, lane, ka); Ku.quad(rb, lane, kb); Ku.quad(rc, lane, kc); Ku.quad(rd, lane, kd);
                Vu.quad(ra, lane, va); Vu.quad(rb, lane, vb); Vu.quad(rc, lane, vc); Vu.quad(rd, lane, vd);
                const float ma = __half2float(mask[ra]), mb = __half2float(mask[rb]);
                const float mc = __half2float(mask[rc]), md = __half2float(mask[rd]);
                row_update2<G>(qsm, lane, ka, va, ma, kb, vb, hb ? mb : -INFINITY, m, l, acc);
                if (hc) row_update2<G>(qsm, lane, kc, vc, mc, kd, vd, hd ? md : -INFINITY, m, l, acc);
            }
        }

        for (int half = 4; half >= 1; half >>= 1) {
            if (w >= half && w < 2 * half) {
                float* bf = mbuf + (w - half) * G * D;
                float* bm = mml + (w - half) * G * 2;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    *reinterpret_cast<float4*>(&bf[g * D + lane * 4]) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
                    if (lane == 0) { bm[g * 2] = m[g]; bm[g * 2 + 1] = l[g]; }
                }
            }
            __syncthreads();
            if (w < half) {
                const float* bf = mbuf + w * G * D;
                const float* bm = mml + w * G * 2;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float mo = bm[g * 2], lo2 = bm[g * 2 + 1], mn = fmaxf(m[g], mo);
                    if (mn == -INFINITY) continue;
                    const float ca = __expf(m[g] - mn), cb = __expf(mo - mn);
                    const float4 u0 = *reinterpret_cast<const float4*>(&bf[g * D + lane * 4]);
                    acc[g][0] = acc[g][0] * ca + u0.x * cb;
                    acc[g][1] = acc[g][1] * ca + u0.y * cb;
                    acc[g][2] = acc[g][2] * ca + u0.z * cb;
                    acc[g][3] = acc[g][3] * ca + u0.w * cb;
                    l[g] = l[g] * ca + lo2 * cb;
                    m[g] = mn;
                }
            }
            __syncthreads();
        }
        if (w == 0) {
            float* pm = P<float>(ws, O_PM);
            float* pl = P<float>(ws, O_PL);
            float* pacc = P<float>(ws, O_PACC);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float* dst = pacc + ((size_t)g * bps + lb) * D + lane * 4;
                *reinterpret_cast<float4*>(dst) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
                if (lane == 0) { pm[g * bps + lb] = m[g]; pl[g * bps + lb] = l[g]; }
            }
        }
    }
    grid_barrier(st0, NB);

    // Combine partial blocks
    if (bps <= 32) {
        for (int o = b * FT + tid; o < n_units * G * D; o += NB * FT) {
            const int u = o / (G * D), g = (o / D) % G, c = o % D;
            void* ws = wsa[u];
            const float* pm = P<float>(ws, O_PM) + g * bps;
            const float* pl = P<float>(ws, O_PL) + g * bps;
            const float* pacc = P<float>(ws, O_PACC) + (size_t)g * bps * D + c;
            float Mx = -INFINITY;
            for (int i = 0; i < bps; ++i) Mx = fmaxf(Mx, ldf(&pm[i]));
            float num = 0.f, den = 0.f;
            for (int i = 0; i < bps; ++i) {
                const float mi = ldf(&pm[i]);
                if (mi != -INFINITY) {
                    const float wt = __expf(mi - Mx);
                    num += wt * ldf(&pacc[(size_t)i * D]);
                    den += wt * ldf(&pl[i]);
                }
            }
            out[o] = den > 0.f ? num / den : 0.f;
        }
    } else {
        for (int o = b * NWARP + w; o < n_units * G * D; o += NB * NWARP) {
            const int u = o / (G * D), g = (o / D) % G, c = o % D;
            void* ws = wsa[u];
            const float* pm = P<float>(ws, O_PM) + g * bps;
            const float* pl = P<float>(ws, O_PL) + g * bps;
            const float* pacc = P<float>(ws, O_PACC) + (size_t)g * bps * D + c;
            float Mx = -INFINITY;
            for (int i = lane; i < bps; i += 32) Mx = fmaxf(Mx, ldf(&pm[i]));
            for (int k = 16; k; k >>= 1) Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, k));
            float num = 0.f, den = 0.f;
            for (int i = lane; i < bps; i += 32) {
                const float mi = ldf(&pm[i]);
                if (mi != -INFINITY) {
                    const float wt = __expf(mi - Mx);
                    num += wt * ldf(&pacc[(size_t)i * D]);
                    den += wt * ldf(&pl[i]);
                }
            }
            num = warp_sum(num); den = warp_sum(den);
            if (lane == 0) out[o] = den > 0.f ? num / den : 0.f;
        }
    }
}

// Common Phase 0: compute valid count, hi, wcut per unit (one mask scan per unique sequence)
__device__ void phase0_status(void* const* wsa, int n_units, int h_kv,
                              const __half* mask0, size_t mstride, int n_kv, int W, int U,
                              int page_align, int build, float* red,
                              int* s_hi, int* s_wcut, int* s_nidx, int* s_due) {
    const unsigned NB = gridDim.x;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    CommonState* st0 = reinterpret_cast<CommonState*>(wsa[0]);
    const int span = (n_kv + (int)NB - 1) / (int)NB;

    // Fix #3: O(1)-in-N Phase-0 fast-path for contiguous decode (avoids O(N) mask scan at 256K-1M).
    // Safe whenever previous step was contiguous (prev_hi == prev_valid > 0), cache didn't shrink,
    // and [prev_hi .. n_kv) only appends contiguous valid cells (plus optional padded -inf tail).
    bool all_fast = !build;
    if (all_fast) {
        for (int u = 0; u < n_units; u += h_kv) {
            CommonState* st = reinterpret_cast<CommonState*>(wsa[u]);
            const int prev_hi = __ldcg(&st->hi);
            const int prev_v  = __ldcg(&st->n_valid);
            const int sq = u / h_kv;
            const __half* mask = mask0 + (size_t)sq * mstride + st->base;
            if (prev_hi <= 0 || prev_hi != prev_v || n_kv < prev_hi || (n_kv - prev_hi) > 512 || !VALID(mask, prev_hi - 1)) {
                all_fast = false;
                break;
            }
            int hi_new = prev_hi;
            while (hi_new < n_kv && VALID(mask, hi_new)) ++hi_new;
            for (int c = hi_new; c < n_kv; ++c) {
                if (VALID(mask, c)) { all_fast = false; break; }
            }
            if (!all_fast) break;
        }
    }
    if (all_fast) {
        for (int u = 0; u < n_units; ++u) {
            CommonState* st = reinterpret_cast<CommonState*>(wsa[u]);
            const int prev_hi = __ldcg(&st->hi);
            const int sq = u / h_kv;
            const __half* mask = mask0 + (size_t)sq * mstride + st->base;
            int hi_new = prev_hi;
            while (hi_new < n_kv && VALID(mask, hi_new)) ++hi_new;
            const int wcut = max(0, hi_new - W);
            const int ni = __ldcg(&st->n_indexed);
            const int tgt = page_align > 1 ? (hi_new / page_align) * page_align : hi_new;
            if (tid == 0) {
                s_hi[u] = hi_new;
                s_wcut[u] = wcut;
                s_nidx[u] = ni;
                s_due[u] = (tgt - ni >= max(U, 1)) ? 1 : 0;
            }
        }
        __syncthreads();
        grid_barrier(st0, NB);
        if (b == 0 && tid == 0) {
            for (int u = 0; u < n_units; ++u) {
                CommonState* st = reinterpret_cast<CommonState*>(wsa[u]);
                st->n_rows = 0;
                st->n_valid = s_hi[u];
                st->hi = s_hi[u];
                st->wcut = s_wcut[u];
                st->due = s_due[u];
            }
        }
        grid_barrier(st0, NB);
        return;
    }

    for (int u = 0; u < n_units; ++u) {
        void* ws = wsa[u];
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        const int sq = u / h_kv;
        if (u % h_kv == 0) {
            const __half* mask = mask0 + (size_t)sq * mstride + st->base;
            int* chc = P<int>(ws, O_CHK);
            int* chm = chc + MAXCHUNK;
            int cnt = 0, mx = -1;
            for (int c = b * span + tid; c < min(n_kv, (b + 1) * span); c += FT) {
                if (VALID(mask, c)) { ++cnt; mx = max(mx, c); }
            }
            const float tc = block_red((float)cnt, red, false);
            const float tm = block_red((float)mx, red, true);
            if (tid == 0) { chc[b] = (int)tc; chm[b] = (int)tm; }
        }
        if (b == 0 && tid == 0) st->n_rows = 0;
    }
    grid_barrier(st0, NB);

    for (int u = w; u < n_units; u += NWARP) {
        void* ws = wsa[u];
        void* ws_lead = wsa[(u / h_kv) * h_kv];
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        const int sq = u / h_kv;
        const __half* mask = mask0 + (size_t)sq * mstride + st->base;
        const int* chc = P<int>(ws_lead, O_CHK);
        const int* chm = chc + MAXCHUNK;
        int tot = 0, hi = 0;
        for (int i = lane; i < (int)NB; i += 32) {
            tot += __ldcg(&chc[i]);
            hi = max(hi, __ldcg(&chm[i]) + 1);
        }
        for (int o = 16; o; o >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, o);
            hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        int need = W, chunk = -1;
        for (int top = (int)NB - 1; top >= 0 && chunk < 0; top -= 32) {
            const int i = top - lane;
            const int c_ = i >= 0 ? __ldcg(&chc[i]) : 0;
            int incl = c_;
            for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
            const unsigned hit = __ballot_sync(0xffffffffu, i >= 0 && incl >= need);
            if (hit) {
                const int L = __ffs(hit) - 1;
                chunk = top - L;
                need -= __shfl_sync(0xffffffffu, incl - c_, L);
            } else {
                need -= __shfl_sync(0xffffffffu, incl, 31);
            }
        }
        int wcut = 0;
        if (chunk >= 0) {
            const int r0 = chunk * span, r1 = min(n_kv, r0 + span);
            for (int top = r1 - 1; top >= r0; top -= 256) {
                const int hi8 = top - 8 * lane;
                unsigned vb = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int c = hi8 - k;
                    if (c >= r0 && VALID(mask, c)) vb |= 1u << k;
                }
                const int v = __popc(vb);
                int incl = v;
                for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
                const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
                if (hit) {
                    const int L = __ffs(hit) - 1;
                    const int nd = need - __shfl_sync(0xffffffffu, incl - v, L);
                    unsigned x = __shfl_sync(0xffffffffu, vb, L);
                    for (int k = 1; k < nd; ++k) x &= x - 1;
                    wcut = top - 8 * L - (__ffs(x) - 1);
                    break;
                }
                need -= __shfl_sync(0xffffffffu, incl, 31);
            }
        }
        if (lane == 0) {
            const int ni = build ? 0 : __ldcg(&st->n_indexed);
            const int tgt = page_align > 1 ? (hi / page_align) * page_align : hi;
            s_hi[u] = hi;
            s_wcut[u] = wcut;
            s_nidx[u] = ni;
            s_due[u] = (tgt - ni >= max(U, 1)) ? 1 : 0;
            if (b == 0) { st->n_valid = tot; st->hi = hi; st->wcut = wcut; st->due = s_due[u]; }
        }
    }
    __syncthreads();
}

// ============================================================================
// 1. IMI D=128 (2 subspaces x 64 dims x 256 centroids = 65,536 cells)
// ============================================================================
struct ImiBlk {
    int rows[32];
    int keys[32];
    unsigned bits;
    unsigned char c1[32], c2[32], ok[32];
    unsigned pad[7];
};
static_assert(sizeof(ImiBlk) % 32 == 0, "align");

constexpr size_t O_IMI_C   = O_BODY;
constexpr size_t O_IMI_CN  = O_IMI_C   + al((size_t)2 * CB * HD * 4);
constexpr size_t O_IMI_TT  = O_IMI_CN  + al((size_t)2 * CB * 4);
constexpr size_t O_IMI_OFF = O_IMI_TT  + al((size_t)MAXG * 2 * CB * 4);
constexpr size_t O_IMI_CUR = O_IMI_OFF + al((size_t)(NC + 1) * 4);
constexpr size_t O_IMI_ASG = O_IMI_CUR + al((size_t)NC * 4);
constexpr size_t O_IMI_BLK = O_IMI_ASG + al((size_t)2 * SMAX * 4);

__device__ __forceinline__ ImiBlk* IMIB(void* ws) { return P<ImiBlk>(ws, O_IMI_BLK); }

__global__ void imi128_km_init(void* ws, KVF16_128 K, int n) { // grid (CB, 2), block HD
    const int c = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const long long src = (long long)c * n / CB;
    P<float>(ws, O_IMI_C)[((size_t)h * CB + c) * HD + d] = K.at(src, h * HD + d);
}
__global__ void imi128_km_norms(void* ws) { // grid (CB, 2), block HD
    const int c = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float v = P<float>(ws, O_IMI_C)[((size_t)h * CB + c) * HD + d];
    __shared__ float red[2];
    float sq = v * v;
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((d & 31) == 0) red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) P<float>(ws, O_IMI_CN)[h * CB + c] = red[0] + red[1];
}
__global__ void __launch_bounds__(256) imi128_assign(void* ws, KVF16_128 K, const __half* mask, int hi, int mode) {
    // grid (NB, 2), block 256: mode 0 = sample [0..S), mode 1 = all cells [0..hi)
    // Tile CB=256 centroids in 2 halves of 128 (32 KB smem, fits inside 48 KB default smem)
    __shared__ float cs[128 * HD];
    __shared__ float cns[CB];
    const int h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float* C = P<float>(ws, O_IMI_C) + (size_t)h * CB * HD;
    const float* CN = P<float>(ws, O_IMI_CN) + h * CB;
    if (tid < CB) cns[tid] = CN[tid];
    __syncthreads();

    const int S = mode == 0 ? min(hi, SMAX) : hi;
    const int gw = blockIdx.x * 8 + w, nwt = gridDim.x * 8;
    for (int base_i = blockIdx.x * 8; base_i < S; base_i += nwt) {
        const int i = base_i + w;
        const bool active = i < S;
        const int cell = active ? (mode == 0 ? HASH_SAMP(i, hi) : i) : 0;
        const bool ok = active && VALID(mask, cell);
        const float x0 = ok ? K.at(cell, h * HD + lane) : 0.f;
        const float x1 = ok ? K.at(cell, h * HD + 32 + lane) : 0.f;
        float best = INFINITY;
        int best_c = 0;
        for (int tile = 0; tile < 2; ++tile) {
            const int c0 = tile * 128;
            __syncthreads();
            for (int x = tid; x < 128 * HD; x += 256) cs[x] = C[(size_t)c0 * HD + x];
            __syncthreads();
            if (ok) {
                for (int c = 0; c < 128; ++c) {
                    float dot = x0 * cs[c * HD + lane] + x1 * cs[c * HD + 32 + lane];
                    dot = warp_sum(dot);
                    const float dist = cns[c0 + c] - 2.f * dot;
                    if (dist < best) { best = dist; best_c = c0 + c; }
                }
            }
        }
        if (active && lane == 0) {
            if (mode == 0) {
                P<int>(ws, O_IMI_ASG)[h * SMAX + i] = ok ? best_c : -1;
            } else {
                ImiBlk& bk = IMIB(ws)[cell >> 5];
                if (h == 0) bk.c1[cell & 31] = (unsigned char)best_c;
                else        bk.c2[cell & 31] = (unsigned char)best_c;
                bk.ok[cell & 31] = ok ? 1 : 0;
            }
        }
    }
}
__global__ void imi128_km_update(void* ws, KVF16_128 K, int hi) { // grid (CB, 2), block HD=64
    const int c = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int S = min(hi, SMAX);
    const int* asg = P<int>(ws, O_IMI_ASG) + h * SMAX;
    float acc = 0.f;
    int cnt = 0;
    for (int i = 0; i < S; ++i) {
        if (asg[i] == c) {
            acc += K.at(HASH_SAMP(i, hi), h * HD + d);
            ++cnt;
        }
    }
    if (cnt > 0) P<float>(ws, O_IMI_C)[((size_t)h * CB + c) * HD + d] = acc / cnt;
}
__global__ void imi128_csr_zero(void* ws) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NC; i += gridDim.x * blockDim.x) P<int>(ws, O_IMI_CUR)[i] = 0;
}
__global__ void imi128_csr_count(void* ws, int hi) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += gridDim.x * blockDim.x) {
        const ImiBlk& bk = IMIB(ws)[i >> 5];
        if (bk.ok[i & 31]) {
            const int cell = (int)bk.c1[i & 31] * CB + (int)bk.c2[i & 31];
            atomicAdd(&P<int>(ws, O_IMI_CUR)[cell], 1);
        }
    }
}
__global__ void __launch_bounds__(1024) imi128_csr_scan(void* ws) {
    __shared__ int sm[32];
    int* cur = P<int>(ws, O_IMI_CUR);
    int* off = P<int>(ws, O_IMI_OFF);
    const int tid = threadIdx.x, per = NC / 1024, b0 = tid * per;
    int loc = 0;
    for (int x = 0; x < per; ++x) loc += cur[b0 + x];
    int tot;
    int run = block_scan_excl<1024>(loc, sm, tot);
    for (int x = 0; x < per; ++x) { const int v = cur[b0 + x]; off[b0 + x] = run; cur[b0 + x] = run; run += v; }
    if (tid == 1023) off[NC] = run;
}
__global__ void imi128_csr_fill(void* ws, int hi) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hi; i += gridDim.x * blockDim.x) {
        const ImiBlk& bk = IMIB(ws)[i >> 5];
        if (bk.ok[i & 31]) {
            const int cell = (int)bk.c1[i & 31] * CB + (int)bk.c2[i & 31];
            const int pos = atomicAdd(&P<int>(ws, O_IMI_CUR)[cell], 1);
            IMIB(ws)[pos >> 5].keys[pos & 31] = i;
        }
    }
}
__global__ void imi128_init_state(void* ws, int base, int hi) {
    CommonState* st = reinterpret_cast<CommonState*>(ws);
    st->base = base; st->n_indexed = hi; st->hi = hi; st->due = 0; st->bar_cnt = 0; st->bar_gen = 0;
}
__global__ void imi128_clear_bits(void* ws, int n_kv) {
    const int NW = (n_kv + 31) / 32;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NW; i += gridDim.x * blockDim.x) IMIB(ws)[i].bits = 0u;
}

template <int G>
__global__ void __launch_bounds__(FT, 1) imi128_step_kernel(
    void* const* wsa, int n_units, int h_kv, const float* Q, KVF16_128 K, KVF16_128 V,
    const __half* mask0, size_t mstride, int n_kv, int M, int W, int U, float scale, float* out) {
    extern __shared__ float smem[];
    __shared__ float red[32];
    __shared__ int smi[32];
    __shared__ int s_hi[MAXUNIT], s_wcut[MAXUNIT], s_nidx[MAXUNIT], s_due[MAXUNIT];
    const unsigned NB = gridDim.x;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    CommonState* st0 = reinterpret_cast<CommonState*>(wsa[0]);

    phase0_status(wsa, n_units, h_kv, mask0, mstride, n_kv, W, U, 1, 0, red, s_hi, s_wcut, s_nidx, s_due);

    // Phase 1: compute t1, t2 (512 dots per Q head), sort t2, binary search top-M, mark postings
    // Split each (unit, head) task across bpt = max(1, NB / n_tasks) blocks so all SMs mark postings in parallel.
    const int n_tasks = n_units * G;
    const int bpt = n_tasks <= (int)NB ? (int)NB / n_tasks : 1;
    for (int task = (n_tasks <= (int)NB ? b / bpt : b);
         task < n_tasks && (n_tasks > (int)NB || b < n_tasks * bpt);
         task += (n_tasks <= (int)NB ? n_tasks : (int)NB)) {
        const int sub = n_tasks <= (int)NB ? b % bpt : 0;
        const int u = task / G, g = task % G;
        void* ws = wsa[u];
        if (s_nidx[u] <= 0) continue;
        float* t1   = smem;
        float* t2s  = t1 + CB;
        int*   i2s  = reinterpret_cast<int*>(t2s + CB);
        int*   nrow = i2s + CB;
        int*   prow = nrow + CB;
        float* qh   = reinterpret_cast<float*>(prow + CB); // D=128 floats

        if (tid < D) qh[tid] = Q[((size_t)u * G + g) * D + tid];
        __syncthreads();

        const float* C = P<float>(ws, O_IMI_C);
        // Each warp computes dot products for 32 centroids of half 0 and half 1
        for (int c = w; c < CB; c += NWARP) {
            const float d0 = qh[lane] * C[c * HD + lane] + qh[32 + lane] * C[c * HD + 32 + lane];
            const float d1 = qh[HD + lane] * C[(CB + c) * HD + lane] + qh[HD + 32 + lane] * C[(CB + c) * HD + 32 + lane];
            const float v0 = warp_sum(d0);
            const float v1 = warp_sum(d1);
            if (lane == 0) { t1[c] = v0; t2s[c] = v1; i2s[c] = c; }
        }
        __syncthreads();

        // Bitonic sort t2s descending
        for (int size = 2; size <= CB; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const bool desc = (tid & size) == 0;
                    if ((t2s[tid] < t2s[j]) == desc) {
                        float a = t2s[tid]; t2s[tid] = t2s[j]; t2s[j] = a;
                        int bi = i2s[tid]; i2s[tid] = i2s[j]; i2s[j] = bi;
                    }
                }
                __syncthreads();
            }
        }

        auto count_ge = [&](float x) {
            int lo = 0, hi = CB;
            while (lo < hi) { const int m = (lo + hi) >> 1; if (t2s[m] >= x) lo = m + 1; else hi = m; }
            return lo;
        };
        const float mx = block_red(t1[tid], red, true);
        const float mn = -block_red(-t1[tid], red, true);
        float lo = mn + t2s[CB - 1], hi = mx + t2s[0];
        for (int itn = 0; itn < 24; ++itn) {
            const float mid = 0.5f * (lo + hi);
            int tot;
            block_scan_excl<FT>(count_ge(mid - t1[tid]), smi, tot);
            if (tot >= M) lo = mid; else hi = mid;
        }
        nrow[tid] = count_ge(lo - t1[tid]);
        __syncthreads();
        int tot;
        const int pre = block_scan_excl<FT>(nrow[tid], smi, tot);
        prow[tid] = pre;
        __syncthreads();

        const int* off = P<int>(ws, O_IMI_OFF);
        ImiBlk* B = IMIB(ws);
        const int per_b = (tot + bpt - 1) / bpt;
        const int p0 = sub * per_b, p1 = min(tot, p0 + per_b);
        for (int pb = p0 + w * 32; pb < p1; pb += FT) {
            const int p = pb + lane;
            int o0 = 0, sz = 0;
            if (p < p1) {
                int a = 0, bb = CB - 1;
                while (a < bb) { const int m = (a + bb + 1) >> 1; if (prow[m] <= p) a = m; else bb = m - 1; }
                const int cell = a * CB + i2s[p - prow[a]];
                o0 = ldi(&off[cell]);
                sz = ldi(&off[cell + 1]) - o0;
            }
            for (int src = 0; src < 32; ++src) {
                const int so = __shfl_sync(0xffffffffu, o0, src);
                const int ss = __shfl_sync(0xffffffffu, sz, src);
                for (int k = lane; k < ss; k += 32) {
                    const int r = ldi(&B[(so + k) >> 5].keys[(so + k) & 31]);
                    atomicOr(&B[r >> 5].bits, 1u << (r & 31));
                }
            }
        }
    }
    grid_barrier(st0, NB);

    // Phase 2: compact selected bits | sink tokens (0..15) | local window W into rows[]
    for (int u = 0; u < n_units; ++u) {
        void* ws = wsa[u];
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        const int sq = u / h_kv;
        const __half* mask = mask0 + (size_t)sq * mstride + st->base;
        const int NW = (n_kv + 31) / 32, wlo = min(s_nidx[u], s_wcut[u]);
        ImiBlk* B = IMIB(ws);
        for (int j0 = b * FT; j0 < NW; j0 += (int)NB * FT) {
            const int j = j0 + tid;
            unsigned word = 0;
            if (j < NW) {
                word = __ldcg(&B[j].bits);
                if (word) B[j].bits = 0u;
                const int lo = j * 32;
                unsigned add = (j == 0) ? 0xFFFFu : 0u; // pin first 16 attention-sink tokens
                if (lo + 32 > wlo) for (int c = max(lo, wlo); c < min(lo + 32, n_kv); ++c) add |= 1u << (c - lo);
                const unsigned w2 = word | add;
                word = 0;
                if (w2) for (int k = 0; k < 32; ++k) if (((w2 >> k) & 1u) && lo + k < n_kv && VALID(mask, lo + k)) word |= 1u << k;
            }
            if (__ballot_sync(0xffffffffu, word != 0) == 0) continue;
            const int cnt = __popc(word);
            int incl = cnt;
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
            int base = 0;
            if (lane == 31) base = atomicAdd(&st->n_rows, incl);
            base = __shfl_sync(0xffffffffu, base, 31);
            int pos = base + incl - cnt;
            while (word) { const int bp = __ffs(word) - 1; B[pos >> 5].rows[pos & 31] = j * 32 + bp; ++pos; word &= word - 1; }
        }
    }
    grid_barrier(st0, NB);

    run_attention_and_combine<G>(wsa, n_units, h_kv, Q, K, V, mask0, mstride, scale, out, smem, NB,
                                 [] __device__ (void* ws, int idx) { return ldi(&IMIB(ws)[idx >> 5].rows[idx & 31]); });
}

// ============================================================================
// 2. Quest D=128 (16-token pages, f16 center + half-width, 2-pass radix select)
// ============================================================================
struct QBlk128 {
    int rows[32];
    unsigned bits, pv, pad[6];
    float sc[MAXG][2];
    __half c[2][D];
    __half h[2][D];
};
static_assert(sizeof(QBlk128) % 32 == 0, "align");
__device__ __forceinline__ QBlk128* QB128(void* ws) { return P<QBlk128>(ws, O_BODY); }

__global__ void quest128_build_kernel(void* ws, KVF16_128 K, const __half* mask, int base, int n_kv) {
    const int tgt = (n_kv / PG) * PG;
    const int npg = tgt / PG;
    const int d = threadIdx.x; // blockDim.x = D = 128
    for (int p = blockIdx.x; p < npg; p += gridDim.x) {
        float mx = -INFINITY, mn = INFINITY;
        bool any = false;
        for (int k = 0; k < PG; ++k) {
            const int c = p * PG + k;
            if (VALID(mask, c)) {
                const float v = K.at(c, d);
                mx = fmaxf(mx, v);
                mn = fminf(mn, v);
                any = true;
            }
        }
        QBlk128& qq = QB128(ws)[p >> 1];
        qq.c[p & 1][d] = __float2half(any ? 0.5f * (mx + mn) : 0.f);
        qq.h[p & 1][d] = __float2half(any ? 0.5f * (mx - mn) : 0.f);
        if (d == 0) {
            if (any) atomicOr(&qq.pv, 1u << (p & 1));
            else     atomicAnd(&qq.pv, ~(1u << (p & 1)));
        }
    }
    const int NW = (n_kv + 31) / 32;
    if (d == 0) {
        for (int j = blockIdx.x; j < NW; j += gridDim.x) QB128(ws)[j].bits = 0u;
    }
    if (blockIdx.x == 0 && d == 0) {
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        st->base = base; st->n_indexed = tgt; st->hi = n_kv; st->due = 0; st->bar_cnt = 0; st->bar_gen = 0;
    }
}

template <int G>
__global__ void __launch_bounds__(FT, 1) quest128_step_kernel(
    void* const* wsa, int n_units, int h_kv, const float* Q, KVF16_128 K, KVF16_128 V,
    const __half* mask0, size_t mstride, int n_kv, int KP, int W, int U, float scale, float* out) {
    extern __shared__ float smem[];
    __shared__ float red[32];
    __shared__ int smi[32];
    __shared__ int s_hi[MAXUNIT], s_wcut[MAXUNIT], s_nidx[MAXUNIT], s_due[MAXUNIT];
    const unsigned NB = gridDim.x;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    CommonState* st0 = reinterpret_cast<CommonState*>(wsa[0]);

    phase0_status(wsa, n_units, h_kv, mask0, mstride, n_kv, W, U, PG, 0, red, s_hi, s_wcut, s_nidx, s_due);

    // Phase 1: page scores (2 pages in flight/warp)
    for (int u = 0; u < n_units; ++u) {
        void* ws = wsa[u];
        const int npg = s_nidx[u] / PG;
        float qr[G][4];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int k = 0; k < 4; ++k) qr[g][k] = Q[((size_t)u * G + g) * D + lane * 4 + k];
        for (int p0 = (b * NWARP + w) * 2; p0 < npg; p0 += (int)NB * NWARP * 2) {
            uint2 cu[2], hu[2];
            unsigned pv[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int p = min(p0 + r, npg - 1);
                const QBlk128& qq = QB128(ws)[p >> 1];
                cu[r] = *reinterpret_cast<const uint2*>(&qq.c[p & 1][lane * 4]);
                hu[r] = *reinterpret_cast<const uint2*>(&qq.h[p & 1][lane * 4]);
                pv[r] = __ldcg(&qq.pv);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int p = p0 + r;
                if (p >= npg) break;
                const __half2* c2 = reinterpret_cast<const __half2*>(&cu[r]);
                const __half2* h2 = reinterpret_cast<const __half2*>(&hu[r]);
                float s[G];
#pragma unroll
                for (int g = 0; g < G; ++g) s[g] = 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float2 cf = __half22float2(c2[k]), hf = __half22float2(h2[k]);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float a0 = qr[g][2 * k], a1 = qr[g][2 * k + 1];
                        s[g] += a0 * cf.x + a1 * cf.y + fabsf(a0) * hf.x + fabsf(a1) * hf.y;
                    }
                }
                const bool ok = (pv[r] >> (p & 1)) & 1u;
                QBlk128& qq = QB128(ws)[p >> 1];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float v = warp_sum(s[g]);
                    if (lane == 0) qq.sc[g][p & 1] = ok ? v : -INFINITY;
                }
            }
        }
    }
    grid_barrier(st0, NB);

    // Phase 2: 2-pass radix select top KP pages per (unit, head)
    for (int task = b; task < n_units * G; task += (int)NB) {
        const int u = task / G, g = task % G;
        void* ws = wsa[u];
        const int npg = s_nidx[u] / PG;
        if (npg <= 0) continue;
        int* hist = reinterpret_cast<int*>(smem);
        QBlk128* qb = QB128(ws);
        unsigned T = 0;
        __syncthreads();
        if (npg > KP) {
            for (int i = tid; i < NBIN; i += FT) hist[i] = 0;
            __syncthreads();
            for (int p = tid; p < npg; p += FT) atomicAdd(&hist[okey(__ldcg(&qb[p >> 1].sc[g][p & 1])) >> 21], 1);
            __syncthreads();
            int above1;
            const int b1 = find_bin(hist, KP, smi, &above1);
            for (int i = tid; i < NBIN; i += FT) hist[i] = 0;
            __syncthreads();
            for (int p = tid; p < npg; p += FT) {
                const unsigned k = okey(__ldcg(&qb[p >> 1].sc[g][p & 1]));
                if ((int)(k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047], 1);
            }
            __syncthreads();
            int above2;
            const int b2 = find_bin(hist, KP - above1, smi, &above2);
            T = ((unsigned)b1 << 21) | ((unsigned)b2 << 10);
        }
        for (int p = tid; p < npg; p += FT) {
            const float v = __ldcg(&qb[p >> 1].sc[g][p & 1]);
            if (v != -INFINITY && okey(v) >= T) atomicOr(&qb[p >> 1].bits, 0xFFFFu << (16 * (p & 1)));
        }
    }
    grid_barrier(st0, NB);

    // Phase 3: compact selected bits | local window W
    for (int u = 0; u < n_units; ++u) {
        void* ws = wsa[u];
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        const int sq = u / h_kv;
        const __half* mask = mask0 + (size_t)sq * mstride + st->base;
        const int NW = (n_kv + 31) / 32, wlo = min(s_nidx[u], s_wcut[u]);
        QBlk128* qb = QB128(ws);
        for (int j0 = b * FT; j0 < NW; j0 += (int)NB * FT) {
            const int j = j0 + tid;
            unsigned word = 0;
            if (j < NW) {
                word = __ldcg(&qb[j].bits);
                if (word) qb[j].bits = 0u;
                const int lo = j * 32;
                unsigned add = (j == 0) ? 0xFFFFu : 0u; // pin first 16 attention-sink tokens
                if (lo + 32 > wlo) for (int c = max(lo, wlo); c < min(lo + 32, n_kv); ++c) add |= 1u << (c - lo);
                const unsigned w2 = word | add;
                word = 0;
                if (w2) for (int k = 0; k < 32; ++k) if (((w2 >> k) & 1u) && lo + k < n_kv && VALID(mask, lo + k)) word |= 1u << k;
            }
            if (__ballot_sync(0xffffffffu, word != 0) == 0) continue;
            const int cnt = __popc(word);
            int incl = cnt;
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
            int base = 0;
            if (lane == 31) base = atomicAdd(&st->n_rows, incl);
            base = __shfl_sync(0xffffffffu, base, 31);
            int pos = base + incl - cnt;
            while (word) { const int bp = __ffs(word) - 1; qb[pos >> 5].rows[pos & 31] = j * 32 + bp; ++pos; word &= word - 1; }
        }
    }
    grid_barrier(st0, NB);

    run_attention_and_combine<G>(wsa, n_units, h_kv, Q, K, V, mask0, mstride, scale, out, smem, NB,
                                 [] __device__ (void* ws, int idx) { return ldi(&QB128(ws)[idx >> 5].rows[idx & 31]); });
}

// ============================================================================
// 3. IVF D=128 (full 128-dim k-means, f16 centroids, size-weighted radix select)
// ============================================================================
struct IvfBlk128 {
    int rows[32];
    int keys[32];
    int cid[32];
    unsigned bits, pad[7];
};
static_assert(sizeof(IvfBlk128) % 32 == 0, "align");

struct IvfLay128 {
    size_t c16, ct, cn, sc, off, cur, sums, cnt, qb, total;
    __host__ __device__ IvfLay128(int nc) {
        size_t o = O_BODY;
        c16  = o; o += al((size_t)nc * D * 2);
        ct   = o; o += al((size_t)nc * D * 4);
        cn   = o; o += al((size_t)nc * 4);
        sc   = o; o += al((size_t)MAXG * nc * 4);
        off  = o; o += al((size_t)(nc + 1) * 4);
        cur  = o; o += al((size_t)nc * 4);
        sums = o; o += al((size_t)nc * D * 4);
        cnt  = o; o += al((size_t)nc * 4);
        qb   = o; total = o;
    }
};
__device__ __forceinline__ IvfBlk128* IVFB128(void* ws, int nc) { return P<IvfBlk128>(ws, IvfLay128(nc).qb); }

__global__ void ivf128_km_init(void* ws, KVF16_128 K, int n, int nc) { // grid nc, block D=128
    const IvfLay128 CL(nc);
    const long long src = (long long)blockIdx.x * n / nc;
    P<float>(ws, CL.sums)[(size_t)blockIdx.x * D + threadIdx.x] = K.at(src, threadIdx.x);
    if (threadIdx.x == 0) P<int>(ws, CL.cnt)[blockIdx.x] = 1;
}
__global__ void ivf128_km_finalize(void* ws, int nc, int iter) { // grid nc, block D=128
    const IvfLay128 CL(nc);
    float* sums = P<float>(ws, CL.sums);
    int* cnt = P<int>(ws, CL.cnt);
    float* ct = P<float>(ws, CL.ct);
    const int c = blockIdx.x, t = threadIdx.x;
    __shared__ float red[4];
    const int m = cnt[c];
    float v = m > 0 ? sums[(size_t)c * D + t] / m : ct[(size_t)t * nc + c];
    if (iter < 0 && m == 0) v = 0.f;
    ct[(size_t)t * nc + c] = v;
    P<__half>(ws, CL.c16)[(size_t)c * D + t] = __float2half(v);
    float sq = v * v;
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    if (t == 0) {
        P<float>(ws, CL.cn)[c] = red[0] + red[1] + red[2] + red[3];
        cnt[c] = 0;
    }
    sums[(size_t)c * D + t] = 0.f;
}
__global__ void __launch_bounds__(256) ivf128_km_assign(void* ws, KVF16_128 K, const __half* mask, int n, int nc, int S, int mode) {
    // mode 0: k-means sample step (updates sums/cnt); mode 1: assign all n cells to qb.cid
    const IvfLay128 CL(nc);
    __shared__ float kt[32 * D];
    __shared__ int idx[32];
    __shared__ float bd[32 * 8];
    __shared__ int bi[32 * 8];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, s0 = blockIdx.x * 32;
    const int lim = mode == 0 ? S : n;
    if (tid < 32) {
        const int i = s0 + tid;
        const int c = i < lim ? (mode == 0 ? HASH_SAMP(i, n) : i) : -1;
        idx[tid] = (c >= 0 && VALID(mask, c)) ? c : -1;
    }
    __syncthreads();
    for (int x = tid; x < 32 * D; x += 256) {
        const int k = x / D, c = idx[k];
        kt[x] = c >= 0 ? K.at(c, x % D) : 0.f;
    }
    __syncthreads();
    const float* CT = P<float>(ws, CL.ct);
    const float* CN = P<float>(ws, CL.cn);
    float best[32]; int bix[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) { best[k] = INFINITY; bix[k] = 0; }
    for (int c = tid; c < nc; c += 256) {
        float acc[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) acc[k] = 0.f;
        for (int dd = 0; dd < D; ++dd) {
            const float cv = CT[(size_t)dd * nc + c];
#pragma unroll
            for (int k = 0; k < 32; ++k) acc[k] += kt[k * D + dd] * cv;
        }
        const float cn = CN[c];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float dist = cn - 2.f * acc[k];
            if (dist < best[k]) { best[k] = dist; bix[k] = c; }
        }
    }
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        float bv = best[k]; int bc = bix[k];
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oc = __shfl_xor_sync(0xffffffffu, bc, o);
            if (ov < bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
        }
        if (lane == 0) { bd[k * 8 + w] = bv; bi[k * 8 + w] = bc; }
    }
    __syncthreads();
    if (tid < 32) {
        float bv = bd[tid * 8]; int bc = bi[tid * 8];
        for (int k = 1; k < 8; ++k) if (bd[tid * 8 + k] < bv) { bv = bd[tid * 8 + k]; bc = bi[tid * 8 + k]; }
        bi[tid] = bc;
        if (mode == 1 && s0 + tid < n) {
            const int cell = s0 + tid;
            IVFB128(ws, nc)[cell >> 5].cid[cell & 31] = idx[tid] >= 0 ? bc : -1;
        }
    }
    __syncthreads();
    if (mode == 0) {
        float* sums = P<float>(ws, CL.sums);
        int* cnt = P<int>(ws, CL.cnt);
        for (int k = 0; k < 32; ++k) {
            if (idx[k] < 0) continue;
            const int bc = bi[k];
            if (tid < D) atomicAdd(&sums[(size_t)bc * D + tid], kt[k * D + tid]);
            if (tid == 0) atomicAdd(&cnt[bc], 1);
        }
    }
}
__global__ void ivf128_csr_build(void* ws, int base, int n, int nc, int phase) {
    const IvfLay128 CL(nc);
    int* cur = P<int>(ws, CL.cur);
    int* off = P<int>(ws, CL.off);
    IvfBlk128* qb = IVFB128(ws, nc);
    if (phase == 0) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nc; i += gridDim.x * blockDim.x) cur[i] = 0;
        const int NW = (n + 31) / 32;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NW; i += gridDim.x * blockDim.x) qb[i].bits = 0u;
    } else if (phase == 1) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            const int c = qb[i >> 5].cid[i & 31];
            if (c >= 0) atomicAdd(&cur[c], 1);
        }
    } else if (phase == 2) { // single block, 256 threads
        __shared__ int sm[32];
        const int tid = threadIdx.x, per = (nc + FT - 1) / FT, b0 = tid * per;
        int loc = 0;
        for (int x = 0; x < per && b0 + x < nc; ++x) loc += cur[b0 + x];
        int tot;
        int run = block_scan_excl<FT>(loc, sm, tot);
        for (int x = 0; x < per && b0 + x < nc; ++x) { const int v = cur[b0 + x]; off[b0 + x] = run; cur[b0 + x] = run; run += v; }
        if (tid == FT - 1) {
            off[nc] = run;
            CommonState* st = reinterpret_cast<CommonState*>(ws);
            st->base = base; st->nc = nc; st->n_indexed = n; st->hi = n; st->due = 0; st->bar_cnt = 0; st->bar_gen = 0;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            const int c = qb[i >> 5].cid[i & 31];
            if (c >= 0) {
                const int pos = atomicAdd(&cur[c], 1);
                qb[pos >> 5].keys[pos & 31] = i;
            }
        }
    }
}

template <int G>
__global__ void __launch_bounds__(FT, 1) ivf128_step_kernel(
    void* const* wsa, int n_units, int h_kv, const float* Q, KVF16_128 K, KVF16_128 V,
    const __half* mask0, size_t mstride, int n_kv, int KP, int W, int U, float scale, float* out) {
    extern __shared__ float smem[];
    __shared__ float red[32];
    __shared__ int smi[32];
    __shared__ int s_hi[MAXUNIT], s_wcut[MAXUNIT], s_nidx[MAXUNIT], s_due[MAXUNIT];
    const unsigned NB = gridDim.x;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    CommonState* st0 = reinterpret_cast<CommonState*>(wsa[0]);

    phase0_status(wsa, n_units, h_kv, mask0, mstride, n_kv, W, U, 1, 0, red, s_hi, s_wcut, s_nidx, s_due);

    // Phase 1: cluster scores q.c (2 clusters in flight/warp)
    for (int u = 0; u < n_units; ++u) {
        void* ws = wsa[u];
        if (s_nidx[u] <= 0) continue;
        const int nc = reinterpret_cast<CommonState*>(ws)->nc;
        const IvfLay128 CL(nc);
        const __half* c16 = P<__half>(ws, CL.c16);
        float* scr = P<float>(ws, CL.sc);
        float qr[G][4];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int k = 0; k < 4; ++k) qr[g][k] = Q[((size_t)u * G + g) * D + lane * 4 + k];
        for (int p0 = (b * NWARP + w) * 2; p0 < nc; p0 += (int)NB * NWARP * 2) {
            uint2 cu[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) cu[r] = *reinterpret_cast<const uint2*>(c16 + (size_t)min(p0 + r, nc - 1) * D + lane * 4);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int p = p0 + r;
                if (p >= nc) break;
                const __half2* c2 = reinterpret_cast<const __half2*>(&cu[r]);
                float s_[G];
#pragma unroll
                for (int g = 0; g < G; ++g) s_[g] = 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float2 cf = __half22float2(c2[k]);
#pragma unroll
                    for (int g = 0; g < G; ++g) s_[g] += qr[g][2 * k] * cf.x + qr[g][2 * k + 1] * cf.y;
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float v = warp_sum(s_[g]);
                    if (lane == 0) scr[(size_t)g * nc + p] = v;
                }
            }
        }
    }
    grid_barrier(st0, NB);

    // Phase 2: size-weighted 2-pass radix select to >= KP rows
    for (int task = b; task < n_units * G; task += (int)NB) {
        const int u = task / G, g = task % G;
        void* ws = wsa[u];
        if (s_nidx[u] <= 0) continue;
        const int nc = reinterpret_cast<CommonState*>(ws)->nc;
        const IvfLay128 CL(nc);
        const float* scr = P<float>(ws, CL.sc) + (size_t)g * nc;
        const int* off = P<int>(ws, CL.off);
        IvfBlk128* qb = IVFB128(ws, nc);
        int* hist = reinterpret_cast<int*>(smem);
        int* lst = hist + NBIN;
        __shared__ int nl;
        __syncthreads();
        if (tid == 0) nl = 0;
        for (int i = tid; i < NBIN; i += FT) hist[i] = 0;
        __syncthreads();
        for (int c = tid; c < nc; c += FT) atomicAdd(&hist[okey(__ldcg(&scr[c])) >> 21], ldi(&off[c + 1]) - ldi(&off[c]));
        __syncthreads();
        int above1;
        const int b1 = find_bin(hist, KP, smi, &above1);
        for (int i = tid; i < NBIN; i += FT) hist[i] = 0;
        __syncthreads();
        for (int c = tid; c < nc; c += FT) {
            const unsigned k = okey(__ldcg(&scr[c]));
            if ((int)(k >> 21) == b1) atomicAdd(&hist[(k >> 10) & 2047], ldi(&off[c + 1]) - ldi(&off[c]));
        }
        __syncthreads();
        int above2;
        const int b2 = find_bin(hist, KP - above1, smi, &above2);
        const unsigned T = ((unsigned)b1 << 21) | ((unsigned)b2 << 10);
        for (int c = tid; c < nc; c += FT) {
            if (okey(__ldcg(&scr[c])) >= T && ldi(&off[c + 1]) > ldi(&off[c])) lst[atomicAdd(&nl, 1)] = c;
        }
        __syncthreads();
        for (int i = w; i < nl; i += NWARP) {
            const int c = lst[i], o0 = ldi(&off[c]), o1 = ldi(&off[c + 1]);
            for (int pp = o0 + lane; pp < o1; pp += 32) {
                const int r = ldi(&qb[pp >> 5].keys[pp & 31]);
                atomicOr(&qb[r >> 5].bits, 1u << (r & 31));
            }
        }
    }
    grid_barrier(st0, NB);

    // Phase 3: compact selected bits | local window W
    for (int u = 0; u < n_units; ++u) {
        void* ws = wsa[u];
        CommonState* st = reinterpret_cast<CommonState*>(ws);
        const int nc = st->nc;
        const int sq = u / h_kv;
        const __half* mask = mask0 + (size_t)sq * mstride + st->base;
        const int NW = (n_kv + 31) / 32, wlo = min(s_nidx[u], s_wcut[u]);
        IvfBlk128* qb = IVFB128(ws, nc);
        for (int j0 = b * FT; j0 < NW; j0 += (int)NB * FT) {
            const int j = j0 + tid;
            unsigned word = 0;
            if (j < NW) {
                word = __ldcg(&qb[j].bits);
                if (word) qb[j].bits = 0u;
                const int lo = j * 32;
                unsigned add = (j == 0) ? 0xFFFFu : 0u; // pin first 16 attention-sink tokens
                if (lo + 32 > wlo) for (int c = max(lo, wlo); c < min(lo + 32, n_kv); ++c) add |= 1u << (c - lo);
                const unsigned w2 = word | add;
                word = 0;
                if (w2) for (int k = 0; k < 32; ++k) if (((w2 >> k) & 1u) && lo + k < n_kv && VALID(mask, lo + k)) word |= 1u << k;
            }
            if (__ballot_sync(0xffffffffu, word != 0) == 0) continue;
            const int cnt = __popc(word);
            int incl = cnt;
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
            int base = 0;
            if (lane == 31) base = atomicAdd(&st->n_rows, incl);
            base = __shfl_sync(0xffffffffu, base, 31);
            int pos = base + incl - cnt;
            while (word) { const int bp = __ffs(word) - 1; qb[pos >> 5].rows[pos & 31] = j * 32 + bp; ++pos; word &= word - 1; }
        }
    }
    grid_barrier(st0, NB);

    run_attention_and_combine<G>(wsa, n_units, h_kv, Q, K, V, mask0, mstride, scale, out, smem, NB,
                                 [] __device__ (void* ws, int idx) {
                                     const int nc = reinterpret_cast<CommonState*>(ws)->nc;
                                     return ldi(&IVFB128(ws, nc)[idx >> 5].rows[idx & 31]);
                                 });
}

template <class Fn>
int persistent_blocks(Fn kernel, size_t smem) {
    int dev = 0, sms = 0, occ = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, FT, smem);
    int nb = sms * max(1, min(occ, 2));
    if (nb > PBF) nb = PBF;
    return nb;
}

} // namespace

// ============================================================================
// C API
// ============================================================================
extern "C" {

size_t imi128_index_bytes(int n_max) {
    const size_t nblk = ((size_t)n_max + 31) / 32;
    return O_IMI_BLK + al(nblk * sizeof(ImiBlk));
}

size_t quest128_index_bytes(int n_max) {
    const size_t nblk = ((size_t)n_max + 31) / 32;
    return O_BODY + al(nblk * sizeof(QBlk128));
}

size_t ivf128_index_bytes(int n_max, int nc) {
    const size_t nblk = ((size_t)n_max + 31) / 32;
    return IvfLay128(nc).total + al(nblk * sizeof(IvfBlk128));
}

void imi128_build(void* ws, const __half* K_head, int k_stride, const __half* mask_row,
                  int base, int n_kv, int iters, cudaStream_t s) {
    KVF16_128 K{K_head + (size_t)base * k_stride, k_stride};
    const __half* mask = mask_row + base;
    imi128_km_init<<<dim3(CB, 2), HD, 0, s>>>(ws, K, n_kv);
    for (int it = 0; it < iters; ++it) {
        imi128_km_norms<<<dim3(CB, 2), HD, 0, s>>>(ws);
        imi128_assign<<<dim3(64, 2), 256, 0, s>>>(ws, K, mask, n_kv, 0);
        imi128_km_update<<<dim3(CB, 2), HD, 0, s>>>(ws, K, n_kv);
    }
    imi128_km_norms<<<dim3(CB, 2), HD, 0, s>>>(ws);
    imi128_assign<<<dim3(128, 2), 256, 0, s>>>(ws, K, mask, n_kv, 1);
    imi128_csr_zero<<<64, 256, 0, s>>>(ws);
    imi128_csr_count<<<256, 256, 0, s>>>(ws, n_kv);
    imi128_csr_scan<<<1, 1024, 0, s>>>(ws);
    imi128_csr_fill<<<256, 256, 0, s>>>(ws, n_kv);
    imi128_clear_bits<<<256, 256, 0, s>>>(ws, n_kv);
    imi128_init_state<<<1, 1, 0, s>>>(ws, base, n_kv);
}

void quest128_build(void* ws, const __half* K_head, int k_stride, const __half* mask_row,
                    int base, int n_kv, cudaStream_t s) {
    KVF16_128 K{K_head + (size_t)base * k_stride, k_stride};
    const __half* mask = mask_row + base;
    quest128_build_kernel<<<256, D, 0, s>>>(ws, K, mask, base, n_kv);
}

void ivf128_build(void* ws, const __half* K_head, int k_stride, const __half* mask_row,
                  int base, int n_kv, int nc, int iters, cudaStream_t s) {
    if (nc > NCMAX) nc = NCMAX;
    KVF16_128 K{K_head + (size_t)base * k_stride, k_stride};
    const __half* mask = mask_row + base;
    const int S = n_kv < SMAX ? n_kv : SMAX;
    ivf128_km_init<<<nc, D, 0, s>>>(ws, K, n_kv, nc);
    ivf128_km_finalize<<<nc, D, 0, s>>>(ws, nc, -1);
    for (int it = 0; it < iters; ++it) {
        ivf128_km_assign<<<(S + 31) / 32, 256, 0, s>>>(ws, K, mask, n_kv, nc, S, 0);
        ivf128_km_finalize<<<nc, D, 0, s>>>(ws, nc, it);
    }
    ivf128_km_assign<<<(n_kv + 31) / 32, 256, 0, s>>>(ws, K, mask, n_kv, nc, S, 1);
    ivf128_csr_build<<<256, 256, 0, s>>>(ws, base, n_kv, nc, 0);
    ivf128_csr_build<<<256, 256, 0, s>>>(ws, base, n_kv, nc, 1);
    ivf128_csr_build<<<1, FT, 0, s>>>(ws, base, n_kv, nc, 2);
    ivf128_csr_build<<<256, 256, 0, s>>>(ws, base, n_kv, nc, 3);
}

#define LAUNCH_D128(KFN, SMEM, ...) do { \
    const int n_units = n_seq * h_kv; \
    KVF16_128 Kk{K, k_stride}, Vk{V, k_stride}; \
    switch (G) { \
        case 4: { int nb = persistent_blocks(KFN<4>, SMEM); KFN<4><<<nb, FT, SMEM, s>>>(ws_dev, n_units, h_kv, Q, Kk, Vk, mask, mstride, n_kv, __VA_ARGS__, scale, out); break; } \
        case 5: { int nb = persistent_blocks(KFN<5>, SMEM); KFN<5><<<nb, FT, SMEM, s>>>(ws_dev, n_units, h_kv, Q, Kk, Vk, mask, mstride, n_kv, __VA_ARGS__, scale, out); break; } \
        case 6: { int nb = persistent_blocks(KFN<6>, SMEM); KFN<6><<<nb, FT, SMEM, s>>>(ws_dev, n_units, h_kv, Q, Kk, Vk, mask, mstride, n_kv, __VA_ARGS__, scale, out); break; } \
        case 8: { int nb = persistent_blocks(KFN<8>, SMEM); KFN<8><<<nb, FT, SMEM, s>>>(ws_dev, n_units, h_kv, Q, Kk, Vk, mask, mstride, n_kv, __VA_ARGS__, scale, out); break; } \
        default: break; \
    } \
} while (0)

void imi128_step_batch(void* const* ws_dev, int n_seq, int h_kv, int G,
                       const float* Q, const __half* K, const __half* V, int k_stride,
                       const __half* mask, size_t mstride, int n_kv,
                       int M, int W, int U, float scale, float* out, cudaStream_t s) {
    constexpr size_t SMEM = (size_t)(5 * MAXG * D + 4 * MAXG * 2) * 4; // ~21 KB (>= 5*256+128 floats)
    LAUNCH_D128(imi128_step_kernel, SMEM, M, W, U);
}

void quest128_step_batch(void* const* ws_dev, int n_seq, int h_kv, int G,
                         const float* Q, const __half* K, const __half* V, int k_stride,
                         const __half* mask, size_t mstride, int n_kv,
                         int pages, int W, int U, float scale, float* out, cudaStream_t s) {
    constexpr size_t SMEM = (size_t)(5 * MAXG * D + 4 * MAXG * 2) * 4; // ~21 KB (>= NBIN*4 = 8 KB)
    LAUNCH_D128(quest128_step_kernel, SMEM, pages, W, U);
}

void ivf128_step_batch(void* const* ws_dev, int n_seq, int h_kv, int G,
                       const float* Q, const __half* K, const __half* V, int k_stride,
                       const __half* mask, size_t mstride, int n_kv,
                       int rows, int W, int U, float scale, float* out, cudaStream_t s) {
    constexpr size_t SMEM = (size_t)(NBIN + NCMAX) * 4; // 40 KB (>= attention smem ~21 KB)
    LAUNCH_D128(ivf128_step_kernel, SMEM, rows, W, U);
}

} // extern "C"
