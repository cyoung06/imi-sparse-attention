// Sparse decode attention hook for FLASH_ATTN_EXT (decode: one query row per sequence, long context).
// Selection method fixed by SP_MODE below (IMI); dense/quest/ivf are tagged variants. KV f16 or q8_0, head dim 256, one KV head per device
// (as under -sm tensor), unified cache: mask row s = sequence s's visible cells. Up to 32 sequences per call.
// One set of per-sequence indexes per (device, layer), keyed by the K cache base pointer. Indexes are (re)built
// eagerly outside CUDA-graph capture when first seen or when the batch shape changes (n_seq differs or n_kv shrinks,
// e.g. after a cache clear); per-step work incl. index refresh is device-side and graph-replay safe.
#include "imi-decode.cuh"
#include "imi-lib.h"
#include "quest-lib.h"
#include "ivf-lib.h"
#include <map>
#include <algorithm>
#include <mutex>
#include <vector>
#include <cstdlib>
#include <cstring>

// kv_rows FA variant: sequence s attends cells rows[j, s] with mask[j, s]. The sparse libraries take one mask row per
// sequence over the whole cache, so scatter: full[s][c] = -inf everywhere, then full[s][rows[j,s]] = mask[j,s] (finite only,
// so padded duplicate row entries carrying -inf cannot clobber a real cell).
static __global__ void sp_fill_ninf(half * full, int n_kv, size_t stride) {
    const int s = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n_kv; c += gridDim.x * blockDim.x) {
        full[(size_t) s * stride + c] = __ushort_as_half((unsigned short) 0xFC00);
    }
}
static __global__ void sp_scatter_rows(half * full, size_t stride, const int32_t * rows, size_t rows_stride,
                                       const half * mask, size_t mask_stride, int n_rows, int n_kv) {
    const int s = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n_rows; j += gridDim.x * blockDim.x) {
        const half m = mask[(size_t) s * mask_stride + j];
        const int  c = rows[(size_t) s * rows_stride + j];
        if (!__hisinf(m) && c >= 0 && c < n_kv) {
            full[(size_t) s * stride + c] = m;
        }
    }
}

enum sparse_mode { SPARSE_NONE = 0, SPARSE_IMI = 1, SPARSE_QUEST = 2, SPARSE_IVF = 3 };

struct sparse_state {
    std::vector<void *> ws;          // per sequence
    void ** ws_dev   = nullptr;      // device array of ws pointers
    int     n_seq    = 0;
    int     n_kv     = 0;            // n_kv at build time
    bool    built    = false;
    half *  full     = nullptr;      // [32][N_MAX] scattered masks (kv_rows path)
    // tiered KV (K/V in pinned host-mapped memory): per-sequence device row caches
    int     host_kv  = -1;           // -1 unknown, 0 device, 1 host-mapped
    std::vector<void *> cache;
    void ** cache_dev = nullptr;
    int     cache_C   = 0;
    int     cache_nmax = 0;
    // per-sequence KV streams: index (and row cache) per absolute stream, device pointer arrays indexed by stream
    std::vector<void *> sws, scache;
    std::vector<char>   s_built;
    std::vector<int>    s_nkv_solo;
    void ** sws_dev    = nullptr;
    void ** scache_dev = nullptr;
};

static std::mutex g_sp_mtx;
static std::map<int, std::pair<half *, size_t>> g_sp_full; // per device: scattered mask buffer, capacity (elements)
static std::map<std::pair<int, const void *>, sparse_state> g_sp;

// Selection method. Alternatives are tagged commits (variant/dense, variant/quest, variant/ivf), not options.
static constexpr sparse_mode SP_MODE = SPARSE_IMI;


// TEMPORARY debug counters (not for commit): sparse hits vs dense fallbacks, split by graph capture state
#include <atomic>
#include <map>
#include <string>
static std::mutex g_spdbg_mtx;
static std::map<std::string, long> g_spdbg;
static long g_spdbg_n = 0;
static void sp_dbg_note(const char * what, int dev, const ggml_tensor * dst, cudaStream_t st) {
    if (dev != 0) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(st, &cs);
    std::lock_guard<std::mutex> lk(g_spdbg_mtx);
    const ggml_tensor * Q = dst->src[0];
    std::string k = std::string(what) + (cs != cudaStreamCaptureStatusNone ? " [captured]" : " [eager]") + " nseq=" + std::to_string((long long) Q->ne[3]) + " nkv=" + std::to_string((long long) (dst->src[1]->ne[1] / 65536)) + "x64K";
    g_spdbg[k]++;
    if (++g_spdbg_n % 4000 == 0) {
        std::string s = "[spdbg]";
        for (auto & e : g_spdbg) s += " | " + e.first + ": " + std::to_string(e.second);
        fprintf(stderr, "%s\n", s.c_str());
    }
}
static bool sp_dbg_count(const char * what, int dev, const ggml_tensor * dst, cudaStream_t st) { sp_dbg_note(what, dev, dst, st); return false; }
static bool sp_dbg_hit(int dev, const ggml_tensor * dst, cudaStream_t st) { sp_dbg_note("HIT", dev, dst, st); return true; }

bool ggml_cuda_imi_decode_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr sparse_mode mode = SP_MODE;
    if (mode == SPARSE_NONE) {
        return sp_dbg_count("fb_mode_none", ctx.device, dst, ctx.stream());
    }
    constexpr int min_ctx  = 32768;          // dense below this many cells
    constexpr int M        = 1730;           // IMI cells probed per head
    constexpr int PAGES    = 512;
    constexpr int IVF_DIV  = 128;            // keys per cluster: 128 ~ AttentionIndex, 32 = finer
    constexpr int IVF_ROWS = 4000;           // per-head row budget
    constexpr int W        = 1024;           // recent window, always attended
    constexpr int U        = 1024;
    constexpr int N_MAX    = 262144 + 8192;
    int dbg                = 0;

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    if (dbg > 0 && Q->ne[0] == 256 && Q->ne[1] == 1) {
        dbg--;
        fprintf(stderr, "[sparse] dev%d Q[%lld,%lld,%lld,%lld] nb[%zu,%zu,%zu] K[%lld,%lld,%lld,%lld] type %d nb1 %zu mask %s[%lld,%lld,%lld,%lld] nb1 %zu src5 %s\n",
            ctx.device, (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
            (long long) K->ne[0], (long long) K->ne[1], (long long) K->ne[2], (long long) K->ne[3], (int) K->type, K->nb[1],
            mask ? "yes" : "no", mask ? (long long) mask->ne[0] : 0LL, mask ? (long long) mask->ne[1] : 0LL, mask ? (long long) mask->ne[2] : 0LL,
            mask ? (long long) mask->ne[3] : 0LL, mask ? mask->nb[1] : 0, dst->src[5] ? "yes" : "no");
        if (dst->src[5]) { const ggml_tensor * r = dst->src[5]; fprintf(stderr, "  rows type %d ne[%lld,%lld] nb[%zu,%zu]  mask nb[%zu,%zu,%zu]  dst ne[%lld,%lld,%lld,%lld] nb[%zu,%zu,%zu]  Qnb3 %zu\n",
            (int) r->type, (long long) r->ne[0], (long long) r->ne[1], r->nb[0], r->nb[1], mask->nb[1], mask->nb[2], mask->nb[3],
            (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3], dst->nb[1], dst->nb[2], dst->nb[3], Q->nb[3]); }
    }

    const bool q8 = K->type == GGML_TYPE_Q8_0;
    const size_t row_bytes = q8 ? 272 : 512;
    const ggml_tensor * rows = dst->src[5];
    if (!mask || sinks || Q->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16 ||
        !(K->type == GGML_TYPE_F16 || q8) || V->type != K->type ||
        Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || Q->ne[2] != 6 ||
        K->ne[2] != 1 || K->nb[1] != row_bytes || V->nb[1] != row_bytes ||
        Q->nb[1] != 6 * 256 * sizeof(float) || Q->nb[2] != 256 * sizeof(float) ||
        dst->type != GGML_TYPE_F32 || dst->nb[1] != 256 * sizeof(float) || !ggml_is_contiguous(dst)) {
        return sp_dbg_count("fb_shape", ctx.device, dst, ctx.stream());
    }
    int n_seq;
    // per-sequence KV streams (non-unified cache): stream s = cells [s*kvs, s*kvs + n_kv) of one buffer
    const bool streams = !rows && K->ne[3] > 1;
    int64_t kvs = 0;
    if (streams) {
        if (q8 || Q->ne[1] != 1 || K->ne[3] != Q->ne[3] || V->ne[3] != K->ne[3] || V->nb[3] != K->nb[3] ||
            K->nb[3] % K->nb[1] != 0 || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != Q->ne[3] ||
            Q->nb[3] != 6 * 256 * sizeof(float)) {
            return sp_dbg_count("fb_streams_shape", ctx.device, dst, ctx.stream());
        }
        kvs = (int64_t) (K->nb[3] / K->nb[1]);
    } else if (K->ne[3] != 1) {
        return sp_dbg_count("fb_k_ne3", ctx.device, dst, ctx.stream());
    }
    if (streams) {
        n_seq = (int) Q->ne[3];
    } else if (rows) {
        // decode with kv_rows: one query row per slice (= sequence)
        if (rows->type != GGML_TYPE_I32 || Q->ne[1] != 1 || rows->ne[1] != Q->ne[3] || rows->nb[0] != sizeof(int32_t) ||
            mask->ne[0] != rows->ne[0] || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != Q->ne[3] ||
            Q->nb[3] != 6 * 256 * sizeof(float)) {
            return sp_dbg_count("fb_rows_shape", ctx.device, dst, ctx.stream());
        }
        n_seq = (int) Q->ne[3];
    } else {
        if (Q->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[1] < Q->ne[1]) {
            return sp_dbg_count("fb_plain_shape", ctx.device, dst, ctx.stream());
        }
        n_seq = (int) Q->ne[1];
    }
    if (n_seq < 1 || n_seq > 32) {
        return sp_dbg_count("fb_n_seq_range", ctx.device, dst, ctx.stream());
    }
    const int n_kv = (int) K->ne[1];
    const int n_max = streams ? (int) std::min<int64_t>(N_MAX, kvs)
                              : (int) std::min<int64_t>(N_MAX, K->view_src ? K->view_src->ne[1] : K->ne[1]);
    { static bool once = false; if (!once) { once = true; fprintf(stderr, "[sparse] n_max %d (cache cells), n_kv %d\n", n_max, n_kv); } }
    const int ctx_per_seq = rows ? (int) rows->ne[0] : n_kv;
    if (ctx_per_seq < min_ctx || n_kv > n_max) {
        return sp_dbg_count("fb_short_or_too_long", ctx.device, dst, ctx.stream());
    }

    const void * key = K->view_src ? K->view_src->data : K->data;
    sparse_state * st;
    {
        std::lock_guard<std::mutex> lock(g_sp_mtx);
        st = &g_sp[{ ctx.device, key }];
    }
    cudaStream_t stream = ctx.stream();
    if (st->host_kv < 0) {
        cudaPointerAttributes attr;
        CUDA_CHECK(cudaPointerGetAttributes(&attr, K->data));
        st->host_kv = attr.type == cudaMemoryTypeHost ? 1 : 0;
    }
    const bool cached = st->host_kv == 1;
    if (q8 && mode == SPARSE_IVF) {
        return sp_dbg_count("fb_ivf_q8", ctx.device, dst, ctx.stream());
    }
    if (cached && q8) {
        return sp_dbg_count("fb_cached_q8", ctx.device, dst, ctx.stream()); // tiered-KV (cached) steps are f16 only
    }
    constexpr int CACHE_C = 32768;
    const half * mk = (const half *) mask->data;
    size_t mstride = mask->nb[1] / sizeof(half);
    if (streams) {
        // Per-sequence KV streams. Index state is per ABSOLUTE stream: a batch may hold any contiguous range of streams
        // [s0, s0 + n_seq) (e.g. one per pipeline view), so state must not be tied to the position inside the batch.
        // All kernels get the start of the whole K/V buffer and each stream's fixed absolute cell offset (a * kvs).
        const ggml_tensor * Ksrc = K->view_src ? K->view_src : K;
        const ggml_tensor * Vsrc = V->view_src ? V->view_src : V;
        const size_t koff = (size_t) ((const char *) K->data - (const char *) Ksrc->data);
        const size_t voff = (size_t) ((const char *) V->data - (const char *) Vsrc->data);
        if (koff % K->nb[3] != 0 || voff % V->nb[3] != 0 || koff / K->nb[3] != voff / V->nb[3]) {
            return sp_dbg_count("fb_streams_offset", ctx.device, dst, ctx.stream());
        }
        const int s0        = (int) (koff / K->nb[3]);
        const int n_streams = (int) (ggml_nbytes(Ksrc) / K->nb[3]);
        if (s0 + n_seq > n_streams) {
            return sp_dbg_count("fb_streams_range", ctx.device, dst, ctx.stream());
        }
        const half * Kabs = (const half *) Ksrc->data;
        const half * Vabs = (const half *) Vsrc->data;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
        const bool capturing = cs != cudaStreamCaptureStatusNone;
        // mask rows of this batch go to their absolute stream rows of one per-device buffer
        half * full;
        {
            std::lock_guard<std::mutex> lock(g_sp_mtx);
            auto & fb = g_sp_full[ctx.device];
            const size_t need = (size_t) n_streams * kvs;
            if (fb.second < need) {
                if (capturing) {
                    return sp_dbg_count("fb_stream_buf_capture", ctx.device, dst, ctx.stream());
                }
                if (fb.first) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaFree(fb.first));
                }
                CUDA_CHECK(cudaMalloc(&fb.first, need * sizeof(half)));
                fb.second = need;
            }
            full = fb.first;
        }
        CUDA_CHECK(cudaMemcpy2DAsync(full + (size_t) s0 * kvs, kvs * sizeof(half), mask->data, mask->nb[3], (size_t) n_kv * sizeof(half), n_seq,
                                     cudaMemcpyDeviceToDevice, stream));
        if ((int) st->sws.size() < n_streams) {
            if (capturing) {
                return sp_dbg_count("fb_build_during_capture", ctx.device, dst, ctx.stream());
            }
            st->sws.resize(n_streams, nullptr);
            st->scache.resize(n_streams, nullptr);
            st->s_built.resize(n_streams, 0);
            st->s_nkv_solo.resize(n_streams, 0);
            if (st->sws_dev)    CUDA_CHECK(cudaFree(st->sws_dev));
            if (st->scache_dev) CUDA_CHECK(cudaFree(st->scache_dev));
            CUDA_CHECK(cudaMalloc(&st->sws_dev,    n_streams * sizeof(void *)));
            CUDA_CHECK(cudaMalloc(&st->scache_dev, n_streams * sizeof(void *)));
            CUDA_CHECK(cudaMemset(st->sws_dev,    0, n_streams * sizeof(void *)));
            CUDA_CHECK(cudaMemset(st->scache_dev, 0, n_streams * sizeof(void *)));
        }
        // a stream needs a (re)build if it was never built, or if it runs alone with fewer cells than when it last ran
        // alone (its cells were cleared and refilled by a new sequence)
        std::vector<int> todo;
        for (int s = 0; s < n_seq; ++s) {
            const int a = s0 + s;
            if (!st->s_built[a] || (n_seq == 1 && n_kv < st->s_nkv_solo[a])) {
                todo.push_back(a);
            }
        }
        if (!todo.empty()) { static std::atomic<int> nb{0}; if (nb++ < 12) fprintf(stderr, "[spdbg] dev%d stream build s0=%d n_seq=%d first=%d n=%zu n_kv=%d\n", ctx.device, s0, n_seq, todo[0], todo.size(), n_kv); }
        if (!todo.empty()) {
            if (capturing) {
                return sp_dbg_count("fb_build_during_capture", ctx.device, dst, ctx.stream());
            }
            const int ivf_nc_max = std::max(16, std::min(8192, n_max / IVF_DIV));
            const int ivf_nc     = std::max(16, std::min(ivf_nc_max, n_kv / IVF_DIV));
            const size_t bytes = mode == SPARSE_IMI ? imi_index_bytes(n_max)
                               : mode == SPARSE_IVF ? ivf_index_bytes(n_max, ivf_nc_max) : quest_index_bytes(n_max);
            const size_t cb = imi_cache_bytes(n_max, CACHE_C);
            for (const int a : todo) {
                if (!st->sws[a]) {
                    CUDA_CHECK(cudaMalloc(&st->sws[a], bytes));
                    CUDA_CHECK(cudaMemcpy(st->sws_dev + a, &st->sws[a], sizeof(void *), cudaMemcpyHostToDevice));
                }
                if (mode == SPARSE_IMI)      imi_build_win  (st->sws[a], Kabs, full, (int) (a * kvs), n_kv, 12, stream);
                else if (mode == SPARSE_IVF) ivf_build_win  (st->sws[a], Kabs, full, (int) (a * kvs), n_kv, ivf_nc, 12, stream);
                else                         quest_build_win(st->sws[a], Kabs, full, (int) (a * kvs), n_kv, stream);
                if (cached) {
                    if (!st->scache[a]) {
                        CUDA_CHECK(cudaMalloc(&st->scache[a], cb));
                        CUDA_CHECK(cudaMemcpy(st->scache_dev + a, &st->scache[a], sizeof(void *), cudaMemcpyHostToDevice));
                    }
                    imi_cache_init(st->scache[a], n_max, CACHE_C, stream);
                }
                st->s_built[a] = 1;
            }
            {
                static int printed = 0;
                if (printed < 4) {
                    size_t fr = 0, tot = 0;
                    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
                    fprintf(stderr, "[sparse] dev%d built stream index for %zu streams (s0 %d, n_max %d, C %d): free %.0f MiB\n",
                            ctx.device, todo.size(), s0, n_max, cached ? CACHE_C : 0, fr / 1048576.0);
                    printed++;
                }
            }
        }
        if (n_seq == 1) {
            st->s_nkv_solo[s0] = n_kv;
        }

        constexpr bool m_fixed_s = false;
        int m_eff_s = M;
        if (!m_fixed_s) {
            m_eff_s = (int) (M * (131072.0 / (double) ctx_per_seq) + 0.5);
            if (m_eff_s > 65536) m_eff_s = 65536;
        }
        float scale_s; memcpy(&scale_s, (const float *) dst->op_params + 0, sizeof(float));
        const float * qs = (const float *) Q->data;
        float * outs = (float *) dst->data;
        void ** wsd = st->sws_dev + s0;
        if (cached) {
            void ** cd = st->scache_dev + s0;
            if (mode == SPARSE_IVF)      ivf_step_batch_cached  (wsd, cd, CACHE_C, n_max, n_seq, qs, Kabs, Vabs, full, 0, n_kv, IVF_ROWS, W, U, scale_s, outs, stream);
            else if (mode == SPARSE_IMI) imi_step_batch_cached  (wsd, cd, CACHE_C, n_max, n_seq, qs, Kabs, Vabs, full, 0, n_kv, m_eff_s, W, U, scale_s, outs, stream);
            else                         quest_step_batch_cached(wsd, cd, CACHE_C, n_max, n_seq, qs, Kabs, Vabs, full, 0, n_kv, PAGES, W, U, scale_s, outs, stream);
            return sp_dbg_hit(ctx.device, dst, ctx.stream());
        }
        if (mode == SPARSE_IVF) {
            ivf_step_batch(wsd, n_seq, qs, Kabs, Vabs, full, 0, n_kv, IVF_ROWS, W, U, scale_s, outs, stream);
        } else if (n_seq == 1) {
            if (mode == SPARSE_IMI) imi_step  (st->sws[s0], qs, 1, Kabs, Vabs, full, n_kv, m_eff_s, W, U, scale_s, outs, stream);
            else                    quest_step(st->sws[s0], qs, 1, Kabs, Vabs, full, n_kv, PAGES,   W, U, scale_s, outs, stream);
        } else {
            if (mode == SPARSE_IMI) imi_step_batch  (wsd, n_seq, qs, Kabs, Vabs, full, 0, n_kv, m_eff_s, W, U, scale_s, outs, stream);
            else                    quest_step_batch(wsd, n_seq, qs, Kabs, Vabs, full, 0, n_kv, PAGES,   W, U, scale_s, outs, stream);
        }
        return sp_dbg_hit(ctx.device, dst, ctx.stream());
    }
    if (false) {
        {
            std::lock_guard<std::mutex> lock(g_sp_mtx);
            auto & fb = g_sp_full[ctx.device];
            const size_t need = (size_t) n_seq * kvs;
            if (fb.second < need) {
                cudaStreamCaptureStatus cs0 = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(stream, &cs0));
                if (cs0 != cudaStreamCaptureStatusNone) {
                    return sp_dbg_count("fb_stream_buf_capture", ctx.device, dst, ctx.stream());
                }
                if (fb.first) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaFree(fb.first));
                }
                CUDA_CHECK(cudaMalloc(&fb.first, need * sizeof(half)));
                fb.second = need;
            }
            st->full = fb.first;
        }
        CUDA_CHECK(cudaMemcpy2DAsync(st->full, kvs * sizeof(half), mask->data, mask->nb[3], (size_t) n_kv * sizeof(half), n_seq,
                                     cudaMemcpyDeviceToDevice, stream));
        mk = st->full;
        mstride = 0;
    }
    if (rows) {
        {
            // one buffer per device shared by all layers (layers run sequentially on the device stream)
            std::lock_guard<std::mutex> lock(g_sp_mtx);
            auto & fb = g_sp_full[ctx.device];
            const size_t need = (size_t) n_seq * n_max;
            if (fb.second < need) {
                cudaStreamCaptureStatus cs0 = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(stream, &cs0));
                if (cs0 != cudaStreamCaptureStatusNone) {
                    return sp_dbg_count("fb_full_buf_capture", ctx.device, dst, ctx.stream());
                }
                if (fb.first) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaFree(fb.first));
                }
                CUDA_CHECK(cudaMalloc(&fb.first, need * sizeof(half)));
                fb.second = need;
            }
            st->full = fb.first;
        }
        const dim3 gf((n_kv + 255) / 256 < 512 ? (n_kv + 255) / 256 : 512, n_seq);
        sp_fill_ninf<<<gf, 256, 0, stream>>>(st->full, n_kv, (size_t) n_max);
        const int n_rows = (int) rows->ne[0];
        const dim3 gs((n_rows + 255) / 256 < 512 ? (n_rows + 255) / 256 : 512, n_seq);
        sp_scatter_rows<<<gs, 256, 0, stream>>>(st->full, (size_t) n_max, (const int32_t *) rows->data, rows->nb[1] / sizeof(int32_t),
                                               mk, mask->nb[3] / sizeof(half), n_rows, n_kv);
        mk = st->full;
        mstride = n_max;
    }

    const bool need_build = !st->built || st->n_seq != n_seq || n_kv < st->n_kv;
    if (need_build) { static std::atomic<int> nb{0}; if (nb++ < 12) fprintf(stderr, "[spdbg] dev%d need_build built=%d st_nseq=%d n_seq=%d st_nkv=%d n_kv=%d\n", ctx.device, (int) st->built, st->n_seq, n_seq, st->n_kv, n_kv); }
    if (need_build) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &cs));
        if (cs != cudaStreamCaptureStatusNone) {
            return sp_dbg_count("fb_build_during_capture", ctx.device, dst, ctx.stream()); // cannot allocate/build while capturing: dense FA for this step
        }
        const int ivf_nc_max = std::max(16, std::min(8192, n_max / IVF_DIV));
        const size_t bytes = mode == SPARSE_IMI ? imi_index_bytes(n_max)
                           : mode == SPARSE_IVF ? ivf_index_bytes(n_max, ivf_nc_max) : quest_index_bytes(n_max);
        while ((int) st->ws.size() < n_seq) {
            void * p = nullptr;
            CUDA_CHECK(cudaMalloc(&p, bytes));
            st->ws.push_back(p);
        }
        if (!st->ws_dev) {
            CUDA_CHECK(cudaMalloc(&st->ws_dev, 32 * sizeof(void *)));
        }
        CUDA_CHECK(cudaMemcpyAsync(st->ws_dev, st->ws.data(), n_seq * sizeof(void *), cudaMemcpyHostToDevice, stream));
        for (int s = 0; s < n_seq; ++s) {
            const half * mrow = mk + (size_t) s * mstride;
            const int ivf_nc = std::max(16, std::min(ivf_nc_max, n_kv / IVF_DIV));
            if (streams) {
                if (mode == SPARSE_IMI)      imi_build_win  (st->ws[s], (const half *) K->data, mk, (int) (s * kvs), n_kv, 12, stream);
                else if (mode == SPARSE_IVF) ivf_build_win  (st->ws[s], (const half *) K->data, mk, (int) (s * kvs), n_kv, ivf_nc, 12, stream);
                else                         quest_build_win(st->ws[s], (const half *) K->data, mk, (int) (s * kvs), n_kv, stream);
                continue;
            }
            if (mode == SPARSE_IVF) {
                ivf_build(st->ws[s], (const half *) K->data, mrow, n_kv, ivf_nc, 12, stream);
                continue;
            }
            if (mode == SPARSE_IMI) {
                if (q8) imi_build_q8(st->ws[s], K->data, mrow, n_kv, 12, stream);
                else    imi_build   (st->ws[s], (const half *) K->data, mrow, n_kv, 12, stream);
            } else {
                if (q8) quest_build_q8(st->ws[s], K->data, mrow, n_kv, stream);
                else    quest_build   (st->ws[s], (const half *) K->data, mrow, n_kv, stream);
            }
        }
        if (cached) {
            const size_t cb = imi_cache_bytes(n_max, CACHE_C);
            if (st->cache_C != CACHE_C || st->cache_nmax != n_max) {
                for (void * p : st->cache) CUDA_CHECK(cudaFree(p));
                st->cache.clear();
                st->cache_C = CACHE_C;
                st->cache_nmax = n_max;
            }
            while ((int) st->cache.size() < n_seq) {
                void * p = nullptr;
                CUDA_CHECK(cudaMalloc(&p, cb));
                st->cache.push_back(p);
            }
            if (!st->cache_dev) {
                CUDA_CHECK(cudaMalloc(&st->cache_dev, 32 * sizeof(void *)));
            }
            CUDA_CHECK(cudaMemcpyAsync(st->cache_dev, st->cache.data(), n_seq * sizeof(void *), cudaMemcpyHostToDevice, stream));
            for (int s2 = 0; s2 < n_seq; ++s2) {
                imi_cache_init(st->cache[s2], n_max, CACHE_C, stream); // cell contents may have changed: start cold
            }
        }
        {
            static int printed = 0;
            if (printed < 4) {
                size_t fr = 0, tot = 0;
                CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
                fprintf(stderr, "[sparse] dev%d built layer index for %d seqs (n_max %d, C %d): free %.0f MiB\n",
                        ctx.device, n_seq, n_max, cached ? CACHE_C : 0, fr / 1048576.0);
                printed++;
            }
        }
        st->n_seq = n_seq;
        st->n_kv  = n_kv;
        st->built = true;
    }
    st->n_kv = n_kv;

    // IMI candidates per M scale with keys per cell (~ctx/65536): LLAMA_IMI_DECODE_M is the M at 128K per sequence and is
    // scaled to keep the candidate count constant (LLAMA_IMI_M_FIXED=1 disables). Quest's page budget is already absolute.
    constexpr bool m_fixed = false;
    int m_eff = M;
    if (!m_fixed) {
        const double sc = 131072.0 / (double) ctx_per_seq;
        m_eff = (int) (M * sc + 0.5);
        if (m_eff > 65536) m_eff = 65536;
    }
    float scale; memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const float * q = (const float *) Q->data;
    float * out = (float *) dst->data;
    if (cached) {
        // LLAMA_IMI_CACHE_STATS=1 (with GGML_CUDA_DISABLE_GRAPHS=1): print misses of the previous step for device 0
        constexpr int cstats = 0;
        if (cstats && ctx.device == 0 && !st->cache.empty()) {
            static std::map<const void *, int> lid;
            static int calls = 0;
            const int L = lid.emplace(key, (int) lid.size()).first->second;
            long long o[4];
            imi_cache_stats(st->cache[0], o);
            if (L == 0) calls++;
            if (calls % 4 == 0) {
                fprintf(stderr, "[cache] step %d layer %2d seq0: epoch %lld misses_last %lld total %lld fallbacks %lld\n", calls, L, o[0], o[1], o[2], o[3]);
            }
        }
        if (mode == SPARSE_IVF) {
            ivf_step_batch_cached(st->ws_dev, st->cache_dev, st->cache_C, n_max, n_seq, q, (const half *) K->data, (const half *) V->data,
                                  mk, mstride, n_kv, IVF_ROWS, W, U, scale, out, stream);
        } else if (mode == SPARSE_IMI) {
            imi_step_batch_cached(st->ws_dev, st->cache_dev, st->cache_C, n_max, n_seq, q, (const half *) K->data, (const half *) V->data,
                                  mk, mstride, n_kv, m_eff, W, U, scale, out, stream);
        } else {
            quest_step_batch_cached(st->ws_dev, st->cache_dev, st->cache_C, n_max, n_seq, q, (const half *) K->data, (const half *) V->data,
                                    mk, mstride, n_kv, PAGES, W, U, scale, out, stream);
        }
        return sp_dbg_hit(ctx.device, dst, ctx.stream());
    }
    if (mode == SPARSE_IVF) {
        ivf_step_batch(st->ws_dev, n_seq, q, (const half *) K->data, (const half *) V->data, mk, mstride, n_kv, IVF_ROWS, W, U, scale, out, stream);
        return sp_dbg_hit(ctx.device, dst, ctx.stream());
    }
    if (n_seq == 1) {
        if (mode == SPARSE_IMI) {
            if (q8) imi_step_q8(st->ws[0], q, 1, K->data, V->data, mk, n_kv, m_eff, W, U, scale, out, stream);
            else    imi_step   (st->ws[0], q, 1, (const half *) K->data, (const half *) V->data, mk, n_kv, m_eff, W, U, scale, out, stream);
        } else {
            if (q8) quest_step_q8(st->ws[0], q, 1, K->data, V->data, mk, n_kv, PAGES, W, U, scale, out, stream);
            else    quest_step   (st->ws[0], q, 1, (const half *) K->data, (const half *) V->data, mk, n_kv, PAGES, W, U, scale, out, stream);
        }
    } else {
        if (mode == SPARSE_IMI) {
            if (q8) imi_step_batch_q8(st->ws_dev, n_seq, q, K->data, V->data, mk, mstride, n_kv, m_eff, W, U, scale, out, stream);
            else    imi_step_batch   (st->ws_dev, n_seq, q, (const half *) K->data, (const half *) V->data, mk, mstride, n_kv, m_eff, W, U, scale, out, stream);
        } else {
            if (q8) quest_step_batch_q8(st->ws_dev, n_seq, q, K->data, V->data, mk, mstride, n_kv, PAGES, W, U, scale, out, stream);
            else    quest_step_batch   (st->ws_dev, n_seq, q, (const half *) K->data, (const half *) V->data, mk, mstride, n_kv, PAGES, W, U, scale, out, stream);
        }
    }
    return sp_dbg_hit(ctx.device, dst, ctx.stream());
}
