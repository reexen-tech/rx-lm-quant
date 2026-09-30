// DCIM page-loop SageAttention (REEX_SAGE_DCIM_DESIGN.md §5.9).
// This is a separate path from the A8W8 SageAttention in reex_sage_fused_*.cu.
// It does not replace that path. Runtime default is off. Enable with
// LLAMA_REEX_SAGE_PAGE=1. When the env is unset, or this kernel rejects the
// node, dispatch falls through to the existing A8W8 kernels and then official FA.
// Enabled at runtime with LLAMA_REEX_SAGE_PAGE=1.
// sP is the exact pmax/255 in FP32. Clamping it up to the FP16 normal floor
// (2^-14) zeroes weak pages in O while l still counts them; on Wiki-103
// 32×4096 that misses the §9 V1 gate (KLD 0.0079 vs 0.0024). FP32 sP lands
// on the software reference. LLAMA_REEX_SAGE_PAGE_FP16SP=1 restores the floor.
// z / s_ch: LLAMA_REEX_SAGE_PAGE_CALIB_FILE loads an offline file (Pile-val dump).
// Without that file the deployment uses z=0, s_ch=1. CALIB=1 freezes on the first
// write with at least 64 visible tokens, then reuses that pair. Later calls do not
// recompute it, so a prefix packed with those values stays valid.
// Frozen z/s_ch keeps an append-only code cache: old tokens are not rewritten.
// Frozen z/s_ch keeps an append-only code cache. Each token of every KV head
// is hashed, K and V together. A shared prefix stays; rewriting starts at the
// first token that differs. Shrinking the visible length only moves n_use.
// n_kv is padded for CUDA graphs, so the live length is the last visible mask column.
// Dump: CALIB_DUMP=path and CALIB_PASS=1 (sums) then CALIB_PASS=2 (amax → file).
// PAGE_VROW=1 stores one sV per token. PAGE_P127=1 quantizes P8 into 0–127.
// GGML_CUDA_DISABLE_GRAPHS=1 while dumping, so every call reaches the host.

#define REEX_SAGE_PAGE_LIB
#include "../../../../src/reex/page_attn/reex_sage_page_attn.cu"

#include "../common.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void page_check(cudaError_t err, const char *what);

int page_env_on(const char *name) {
    const char *e = std::getenv(name);
    if (!e || !e[0]) return 0;
    return (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y') ? 1 : 0;
}

// Unset keeps def. A set value is on only for 1/t/y.
int page_env_default(const char *name, int def) {
    const char *e = std::getenv(name);
    if (!e || !e[0]) return def;
    return (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y') ? 1 : 0;
}

// Offline z / s_ch. File layout: magic RXPGZ001, then n_layer, n_kv, D, and three
// arrays [layer, kv head, 256] of float (z, s_ch_K, s_ch_V).
struct PageOfflineCalib {
    static constexpr int kL = 64;
    static constexpr int kH = 32;
    static constexpr int kD = 256;
    int pass = 0;
    std::string dump_path;
    std::string file_path;
    bool loaded = false;
    int n_layer = 0;
    int n_kv = 0;
    std::vector<float> z, schK, schV;
    float *dev = nullptr;
    double sumK[kL][kH][kD]{};
    int64_t count[kL]{};
    float amaxK[kL][kH][kD]{};
    float amaxV[kL][kH][kD]{};
    int n_kv_seen = -1;
    bool warned_layer = false;

    PageOfflineCalib() { init(); }
    ~PageOfflineCalib() { flush(); }

    void init() {
        const char *dump = std::getenv("LLAMA_REEX_SAGE_PAGE_CALIB_DUMP");
        const char *file = std::getenv("LLAMA_REEX_SAGE_PAGE_CALIB_FILE");
        if (dump && dump[0]) {
            dump_path = dump;
            const char *p = std::getenv("LLAMA_REEX_SAGE_PAGE_CALIB_PASS");
            pass = (p && p[0] == '2') ? 2 : 1;
            fprintf(stderr, "reex_sage_page: calib dump pass %d → %s\n", pass, dump_path.c_str());
            return;
        }
        if (file && file[0]) file_path = file;
    }

    void load_sums(const std::string & path) {
        std::ifstream in(path, std::ios::binary);
        char magic[8] = {};
        int32_t nl = 0, nk = 0, d = 0;
        if (!in.read(magic, 8) || std::memcmp(magic, "RXPGS001", 8) != 0) {
            fprintf(stderr, "reex_sage_page: missing sum file %s\n", path.c_str());
            pass = 0;
            return;
        }
        in.read(reinterpret_cast<char *>(&nl), 4);
        in.read(reinterpret_cast<char *>(&nk), 4);
        in.read(reinterpret_cast<char *>(&d), 4);
        if (!in || nl != kL || nk > kH || d != kD) {
            fprintf(stderr, "reex_sage_page: bad sum file %s\n", path.c_str());
            pass = 0;
            return;
        }
        n_kv_seen = nk;
        in.read(reinterpret_cast<char *>(count), sizeof(count));
        std::vector<double> packed((size_t)kL * nk * kD);
        in.read(reinterpret_cast<char *>(packed.data()), packed.size() * 8);
        if (!in) {
            pass = 0;
            return;
        }
        for (int L = 0; L < kL; ++L) {
            for (int h = 0; h < nk; ++h) {
                for (int c = 0; c < kD; ++c) {
                    sumK[L][h][c] = packed[((size_t)L * nk + h) * kD + c];
                }
            }
        }
    }

    void load_file(const char * path) {
        std::ifstream in(path, std::ios::binary);
        char magic[8] = {};
        int32_t ver = 0, nl = 0, nk = 0, d = 0, reserved = 0;
        if (!in.read(magic, 8) || std::memcmp(magic, "RXPGZ001", 8) != 0) {
            fprintf(stderr, "reex_sage_page: cannot read calib %s\n", path);
            return;
        }
        in.read(reinterpret_cast<char *>(&ver), 4);
        in.read(reinterpret_cast<char *>(&nl), 4);
        in.read(reinterpret_cast<char *>(&nk), 4);
        in.read(reinterpret_cast<char *>(&d), 4);
        in.read(reinterpret_cast<char *>(&reserved), 4);
        if (!in || ver != 1 || d != kD || nl < 1 || nk < 1 || nk > kH) {
            fprintf(stderr, "reex_sage_page: bad calib header %s\n", path);
            return;
        }
        const size_t n = (size_t)nl * nk * kD;
        z.resize(n);
        schK.resize(n);
        schV.resize(n);
        in.read(reinterpret_cast<char *>(z.data()), n * 4);
        in.read(reinterpret_cast<char *>(schK.data()), n * 4);
        in.read(reinterpret_cast<char *>(schV.data()), n * 4);
        if (!in) {
            fprintf(stderr, "reex_sage_page: short calib %s\n", path);
            return;
        }
        n_layer = nl;
        n_kv = nk;
        page_check(cudaMalloc(&dev, n * 3 * 4), "calib malloc");
        page_check(cudaMemcpy(dev, z.data(), n * 4, cudaMemcpyHostToDevice), "calib z");
        page_check(cudaMemcpy(dev + n, schK.data(), n * 4, cudaMemcpyHostToDevice), "calib sk");
        page_check(cudaMemcpy(dev + 2 * n, schV.data(), n * 4, cudaMemcpyHostToDevice), "calib sv");
        loaded = true;
        fprintf(stderr, "reex_sage_page: offline z/s_ch %s layers=%d kv=%d\n", path, nl, nk);
    }

    void fold_sum(const float * src, int heads, int n_kv_heads, int layer) {
        for (int h = 0; h < heads; ++h) {
            int kv = h % n_kv_heads;
            for (int c = 0; c < kD; ++c) sumK[layer][kv][c] += (double)src[(size_t)h * kD + c];
        }
    }

    void fold_max(const float * src, int heads, int n_kv_heads, int layer, float dst[kL][kH][kD]) {
        for (int h = 0; h < heads; ++h) {
            int kv = h % n_kv_heads;
            for (int c = 0; c < kD; ++c) {
                float v = src[(size_t)h * kD + c];
                dst[layer][kv][c] = fmaxf(dst[layer][kv][c], v);
            }
        }
    }

    // 1: device z/sch filled from the file. 2: caller must use z=0 (dump). 0: caller decides.
    int apply(int layer, int n_kv_heads, int n_batch, int n_tokens,
              const float * Kh, const float * Vh,
              float * z_dst, float * schK_dst, float * schV_dst, cudaStream_t stream,
              const int * n_lim) {
        const int heads = n_batch * n_kv_heads;
        if (pass == 2 && n_kv_seen < 0) load_sums(dump_path + ".sum");
        if (pass != 0) {
            if (n_tokens < 64 || layer < 0 || layer >= kL || n_kv_heads > kH || n_kv_heads < 1) return 2;
            if (n_kv_seen < 0) n_kv_seen = n_kv_heads;
            if (n_kv_heads != n_kv_seen) return 2;
            std::vector<float> tmp((size_t)heads * kD);
            if (pass == 1) {
                kernel_row_sum<<<heads, kD, 0, stream>>>(Kh, z_dst, n_tokens, n_lim, n_kv_heads);
                page_check(cudaStreamSynchronize(stream), "sum sync");
                page_check(cudaMemcpy(tmp.data(), z_dst, tmp.size() * 4, cudaMemcpyDeviceToHost), "sum copy");
                fold_sum(tmp.data(), heads, n_kv_heads, layer);
                if (n_lim && n_batch > 0 && n_batch <= 64) {
                    std::vector<int> nu((size_t)n_batch);
                    page_check(cudaMemcpy(nu.data(), n_lim, (size_t)n_batch * sizeof(int), cudaMemcpyDeviceToHost), "n_use copy");
                    int64_t add = 0;
                    for (int v : nu) if (v > 0) add += v;
                    count[layer] += add;
                } else {
                    count[layer] += (int64_t)n_tokens * n_batch;
                }
            } else {
                std::vector<float> hz((size_t)heads * kD);
                for (int h = 0; h < heads; ++h) {
                    int kv = h % n_kv_heads;
                    for (int c = 0; c < kD; ++c) {
                        hz[(size_t)h * kD + c] = count[layer] > 0
                            ? (float)(sumK[layer][kv][c] / (double)count[layer]) : 0.f;
                    }
                }
                page_check(cudaMemcpy(z_dst, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice), "z scatter");
                kernel_row_amax<<<heads, kD, 0, stream>>>(Kh, z_dst, schK_dst, n_tokens, 1, n_lim, n_kv_heads);
                kernel_row_amax<<<heads, kD, 0, stream>>>(Vh, nullptr, schV_dst, n_tokens, 0, n_lim, n_kv_heads);
                page_check(cudaStreamSynchronize(stream), "amax sync");
                page_check(cudaMemcpy(tmp.data(), schK_dst, tmp.size() * 4, cudaMemcpyDeviceToHost), "amaxK");
                fold_max(tmp.data(), heads, n_kv_heads, layer, amaxK);
                page_check(cudaMemcpy(tmp.data(), schV_dst, tmp.size() * 4, cudaMemcpyDeviceToHost), "amaxV");
                fold_max(tmp.data(), heads, n_kv_heads, layer, amaxV);
            }
            return 2;
        }
        if (!file_path.empty() && !loaded) {
            load_file(file_path.c_str());
            if (!loaded) file_path.clear();
        }
        if (!loaded) return 0;
        if (layer < 0 || layer >= n_layer || n_kv_heads != n_kv) {
            if (!warned_layer) {
                warned_layer = true;
                fprintf(stderr, "reex_sage_page: calib layer %d kv %d does not match file (%d, %d); z=0\n",
                        layer, n_kv_heads, n_layer, n_kv);
            }
            return 2;
        }
        const size_t plane = (size_t)n_kv * kD;
        const float * base = dev + (size_t)layer * plane;
        copy_layer_calib<<<heads, kD, 0, stream>>>(base, z_dst, n_kv, n_batch);
        copy_layer_calib<<<heads, kD, 0, stream>>>(dev + (size_t)n_layer * plane + (size_t)layer * plane, schK_dst, n_kv, n_batch);
        copy_layer_calib<<<heads, kD, 0, stream>>>(dev + 2 * (size_t)n_layer * plane + (size_t)layer * plane, schV_dst, n_kv, n_batch);
        return 1;
    }

    static void sch_from_amax(const float * amax, float * sch) {
        float a[kD];
        double logs = 0.0;
        for (int c = 0; c < kD; ++c) {
            a[c] = fmaxf(amax[c], 1e-6f);
            logs += std::log((double)a[c]);
        }
        const float abar = expf((float)(logs / kD));
        for (int c = 0; c < kD; ++c) {
            float sc = a[c] / abar;
            if (sc < 0.125f) sc = 0.125f;
            if (sc > 8.f) sc = 8.f;
            sch[c] = sc;
        }
    }

    void flush() {
        if (dump_path.empty() || n_kv_seen < 1) return;
        if (pass == 1) {
            std::ofstream out(dump_path + ".sum", std::ios::binary);
            int32_t nl = kL, nk = n_kv_seen, d = kD;
            out.write("RXPGS001", 8);
            out.write(reinterpret_cast<char *>(&nl), 4);
            out.write(reinterpret_cast<char *>(&nk), 4);
            out.write(reinterpret_cast<char *>(&d), 4);
            out.write(reinterpret_cast<char *>(count), sizeof(count));
            std::vector<double> packed((size_t)kL * nk * kD);
            for (int L = 0; L < kL; ++L) {
                for (int h = 0; h < nk; ++h) {
                    for (int c = 0; c < kD; ++c) packed[((size_t)L * nk + h) * kD + c] = sumK[L][h][c];
                }
            }
            out.write(reinterpret_cast<char *>(packed.data()), packed.size() * 8);
            fprintf(stderr, "reex_sage_page: wrote %s.sum kv=%d\n", dump_path.c_str(), nk);
            dump_path.clear();
            return;
        }
        if (pass != 2) return;
        const int nk = n_kv_seen;
        std::vector<float> oz((size_t)kL * nk * kD, 0.f), ok(oz), ov(oz);
        int n_used = 0;
        int64_t tokens = 0;
        for (int L = 0; L < kL; ++L) {
            if (count[L] <= 0) {
                for (int h = 0; h < nk; ++h) {
                    for (int c = 0; c < kD; ++c) {
                        ok[((size_t)L * nk + h) * kD + c] = 1.f;
                        ov[((size_t)L * nk + h) * kD + c] = 1.f;
                    }
                }
                continue;
            }
            n_used++;
            tokens += count[L];
            for (int h = 0; h < nk; ++h) {
                float zz[kD], ak[kD], av[kD], sk[kD], sv[kD];
                for (int c = 0; c < kD; ++c) {
                    zz[c] = (float)(sumK[L][h][c] / (double)count[L]);
                    ak[c] = amaxK[L][h][c];
                    av[c] = amaxV[L][h][c];
                }
                sch_from_amax(ak, sk);
                sch_from_amax(av, sv);
                for (int c = 0; c < kD; ++c) {
                    oz[((size_t)L * nk + h) * kD + c] = zz[c];
                    ok[((size_t)L * nk + h) * kD + c] = sk[c];
                    ov[((size_t)L * nk + h) * kD + c] = sv[c];
                }
            }
        }
        std::ofstream out(dump_path, std::ios::binary);
        int32_t ver = 1, nl = kL, nk32 = nk, d = kD, reserved = 0;
        out.write("RXPGZ001", 8);
        out.write(reinterpret_cast<char *>(&ver), 4);
        out.write(reinterpret_cast<char *>(&nl), 4);
        out.write(reinterpret_cast<char *>(&nk32), 4);
        out.write(reinterpret_cast<char *>(&d), 4);
        out.write(reinterpret_cast<char *>(&reserved), 4);
        out.write(reinterpret_cast<char *>(oz.data()), oz.size() * 4);
        out.write(reinterpret_cast<char *>(ok.data()), ok.size() * 4);
        out.write(reinterpret_cast<char *>(ov.data()), ov.size() * 4);
        fprintf(stderr, "reex_sage_page: wrote %s layers_used=%d tokens=%lld\n",
                dump_path.c_str(), n_used, (long long)tokens);
        dump_path.clear();
    }
};

PageOfflineCalib g_page_calib;

int qkv_type_code(ggml_type t) {
    if (t == GGML_TYPE_F32) return 0;
    if (t == GGML_TYPE_F16) return 1;
    if (t == GGML_TYPE_BF16) return 2;
    return -1;
}

__device__ float page_ld(const char *p, int typ) {
    if (typ == 0) return *reinterpret_cast<const float *>(p);
    if (typ == 1) return __half2float(*reinterpret_cast<const __half *>(p));
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(p));
}

// Flash Q is [D, n_tokens, n_q_heads, batch]. Packed Q is [kv_head, token * gqa + g, D].
__global__ void page_gather_q(const char *src, int typ, size_t nb0, size_t nb1, size_t nb2, size_t nb3,
                              int n_tokens, int gqa, int n_kv_heads, int n_batch, float q_mul, float *dst) {
    const size_t nq = (size_t)n_tokens * (size_t)gqa;
    const size_t total = (size_t)n_batch * (size_t)n_kv_heads * nq * 256;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int d = (int)(i % 256);
        const size_t row = i / 256;
        const int g = (int)(row % (size_t)gqa);
        const size_t rest = row / (size_t)gqa;
        const int t = (int)(rest % (size_t)n_tokens);
        const int kvh = (int)((rest / (size_t)n_tokens) % (size_t)n_kv_heads);
        const int b = (int)(rest / (size_t)n_tokens / (size_t)n_kv_heads);
        const int qh = kvh * gqa + g;
        const char *p = src + (size_t)d * nb0 + (size_t)t * nb1 + (size_t)qh * nb2 + (size_t)b * nb3;
        dst[i] = page_ld(p, typ) * q_mul;
    }
}

// Flash K/V is [D, n_kv, n_kv_heads, batch]. Packed is [kv_head, token, D].
__global__ void page_gather_kv(const char *src, int typ, size_t nb0, size_t nb1, size_t nb2, size_t nb3,
                               int n_kv, int n_kv_heads, int n_batch, float *dst) {
    const size_t total = (size_t)n_batch * (size_t)n_kv_heads * (size_t)n_kv * 256;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int d = (int)(i % 256);
        const size_t row = i / 256;
        const int t = (int)(row % (size_t)n_kv);
        const int kvh = (int)((row / (size_t)n_kv) % (size_t)n_kv_heads);
        const int b = (int)(row / (size_t)n_kv / (size_t)n_kv_heads);
        const char *p = src + (size_t)d * nb0 + (size_t)t * nb1 + (size_t)kvh * nb2 + (size_t)b * nb3;
        dst[i] = page_ld(p, typ);
    }
}

// Packed O is [kv_head, token * gqa + g, D]. Flash dst is [D, n_q_heads, n_tokens, batch], F32.
__global__ void page_scatter(const float *O, char *dst, size_t nb0, size_t nb1, size_t nb2, size_t nb3,
                             int n_tokens, int gqa, int n_kv_heads, int n_batch) {
    const size_t nq = (size_t)n_tokens * (size_t)gqa;
    const size_t total = (size_t)n_batch * (size_t)n_kv_heads * nq * 256;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int d = (int)(i % 256);
        const size_t row = i / 256;
        const int g = (int)(row % (size_t)gqa);
        const size_t rest = row / (size_t)gqa;
        const int t = (int)(rest % (size_t)n_tokens);
        const int kvh = (int)((rest / (size_t)n_tokens) % (size_t)n_kv_heads);
        const int b = (int)(rest / (size_t)n_tokens / (size_t)n_kv_heads);
        const int qh = kvh * gqa + g;
        float *out = reinterpret_cast<float *>(dst + (size_t)d * nb0 + (size_t)qh * nb1 + (size_t)t * nb2 + (size_t)b * nb3);
        *out = O[i];
    }
}

void page_check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        GGML_ABORT("reex_sage_page: %s: %s", what, cudaGetErrorString(err));
    }
}

// llama.cpp pads n_kv so the graph shape stays fixed. Padded slots are masked.
// n_use is the highest visible key index plus one, per batch.
__global__ void page_mask_nuse(const __half *mask, int n_kv, int n_qrows, int stride, int mask_batch_stride, int *n_use) {
    const int b = (int)blockIdx.x;
    const __half *base = mask ? mask + (size_t)b * (size_t)mask_batch_stride : nullptr;
    __shared__ int smax;
    if (threadIdx.x == 0) smax = -1;
    __syncthreads();
    for (int t = (int)threadIdx.x; t < n_kv; t += (int)blockDim.x) {
        bool vis = base == nullptr;
        if (!vis) {
            for (int q = 0; q < n_qrows; ++q) {
                if (__half2float(base[(size_t)q * (size_t)stride + t]) > -1.0e5f) {
                    vis = true;
                    break;
                }
            }
        }
        if (vis) atomicMax(&smax, t);
    }
    __syncthreads();
    if (threadIdx.x == 0) n_use[b] = smax + 1;
}

__global__ void page_cache_move(const int8_t *src, int8_t *dst, int np_old, int np_new) {
    const int page = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int8_t *s = src + ((size_t)h * np_old + page) * (4 * 64 * 64);
    int8_t *d = dst + ((size_t)h * np_new + page) * (4 * 64 * 64);
    for (int i = threadIdx.x; i < 4 * 64 * 64; i += blockDim.x) d[i] = s[i];
}

__global__ void page_cache_move_half(const __half *src, __half *dst, int np_old, int np_new) {
    const int page = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const __half *s = src + ((size_t)h * np_old + page) * (4 * 64);
    __half *d = dst + ((size_t)h * np_new + page) * (4 * 64);
    for (int i = threadIdx.x; i < 4 * 64; i += blockDim.x) d[i] = s[i];
}

struct PageKvSlot {
    static constexpr int kMaxBatch = 8;
    int cap = 0;
    int np = 0;
    int n_kv_heads = -1;
    int n_batch = -1;
    int8_t *K8 = nullptr;
    int8_t *V8 = nullptr;
    __half *sK = nullptr;
    __half *sV = nullptr;
    int *n_stored = nullptr;
    int *n_use = nullptr;
    uint64_t *hash_saved = nullptr;
    uint64_t *hash_cur = nullptr;

    void release() {
        cudaFree(K8);
        cudaFree(V8);
        cudaFree(sK);
        cudaFree(sV);
        cudaFree(n_stored);
        cudaFree(n_use);
        cudaFree(hash_saved);
        cudaFree(hash_cur);
        K8 = nullptr;
        V8 = nullptr;
        sK = nullptr;
        sV = nullptr;
        n_stored = nullptr;
        n_use = nullptr;
        hash_saved = nullptr;
        hash_cur = nullptr;
        cap = 0;
        np = 0;
        n_kv_heads = -1;
        n_batch = -1;
    }

    void ensure(int heads, int n_kv, int kv_heads, int n_batch_in, cudaStream_t stream) {
        if (n_kv_heads != kv_heads || n_batch != n_batch_in) release();
        n_kv_heads = kv_heads;
        n_batch = n_batch_in;
        if (!n_stored) {
            page_check(cudaMalloc(&n_stored, kMaxBatch * sizeof(int)), "n_stored");
            page_check(cudaMalloc(&n_use, kMaxBatch * sizeof(int)), "n_use");
            page_check(cudaMemset(n_stored, 0, kMaxBatch * sizeof(int)), "n_stored zero");
            page_check(cudaMemset(n_use, 0, kMaxBatch * sizeof(int)), "n_use zero");
        }
        if (cap >= n_kv && K8) return;
        cudaStreamCaptureStatus capst = cudaStreamCaptureStatusNone;
        cudaStreamGetCaptureInfo(stream, &capst, nullptr);
        if (capst == cudaStreamCaptureStatusActive && K8) {
            GGML_ABORT("reex_sage_page: KV cache cap %d < n_kv %d during CUDA graph capture", cap, n_kv);
        }
        int new_cap = cap == 0 ? (n_kv > 8192 ? n_kv : 8192) : cap;
        while (new_cap < n_kv) new_cap *= 2;
        new_cap = (new_cap + 63) & ~63;
        const int np_new = new_cap / 64;
        int8_t *k2 = nullptr;
        int8_t *v2 = nullptr;
        __half *sk2 = nullptr;
        __half *sv2 = nullptr;
        const size_t codes = (size_t)heads * np_new * 4 * 64 * 64;
        const size_t scales = (size_t)heads * np_new * 4 * 64;
        page_check(cudaMalloc(&k2, codes), "K8 cache");
        page_check(cudaMalloc(&v2, codes), "V8 cache");
        page_check(cudaMalloc(&sk2, scales * sizeof(__half)), "sK cache");
        page_check(cudaMalloc(&sv2, scales * sizeof(__half)), "sV cache");
        page_check(cudaMemset(k2, 0, codes), "K8 zero");
        page_check(cudaMemset(v2, 0, codes), "V8 zero");
        page_check(cudaMemset(sk2, 0, scales * sizeof(__half)), "sK zero");
        page_check(cudaMemset(sv2, 0, scales * sizeof(__half)), "sV zero");
        uint64_t *hs2 = nullptr;
        uint64_t *hc2 = nullptr;
        const size_t nh = (size_t)n_batch_in * (size_t)new_cap;
        page_check(cudaMalloc(&hs2, nh * sizeof(uint64_t)), "hash saved");
        page_check(cudaMalloc(&hc2, nh * sizeof(uint64_t)), "hash cur");
        page_check(cudaMemset(hs2, 0, nh * sizeof(uint64_t)), "hash saved zero");
        page_check(cudaMemset(hc2, 0, nh * sizeof(uint64_t)), "hash cur zero");
        if (K8 && np > 0) {
            page_cache_move<<<dim3(np, heads), 256, 0, stream>>>(K8, k2, np, np_new);
            page_cache_move<<<dim3(np, heads), 256, 0, stream>>>(V8, v2, np, np_new);
            page_cache_move_half<<<dim3(np, heads), 256, 0, stream>>>(sK, sk2, np, np_new);
            page_cache_move_half<<<dim3(np, heads), 256, 0, stream>>>(sV, sv2, np, np_new);
            if (hash_saved && cap > 0) {
                page_hash_move<<<n_batch_in, 256, 0, stream>>>(hash_saved, hs2, cap, new_cap, cap);
            }
            page_check(cudaGetLastError(), "cache grow launch");
            page_check(cudaStreamSynchronize(stream), "cache grow");
        }
        cudaFree(K8);
        cudaFree(V8);
        cudaFree(sK);
        cudaFree(sV);
        cudaFree(hash_saved);
        cudaFree(hash_cur);
        K8 = k2;
        V8 = v2;
        sK = sk2;
        sV = sv2;
        hash_saved = hs2;
        hash_cur = hc2;
        cap = new_cap;
        np = np_new;
    }
};

PageKvSlot g_kv_cache[64];

template <int kOnline, int kF32, int kPden>
void page_launch_sage(const int8_t *K8, const int8_t *V8, const __half *sK, const __half *sV,
                      const float *schK, const float *schV, const float *Q, float *O, float *Swork,
                      int n_kv, int nq, int np, int gqa, const __half *mask, int mask_stride,
                      int n_kv_heads, int mask_batch_stride, int heads, cudaStream_t stream) {
    sage_attn<kOnline, kF32, kPden><<<dim3(nq, heads), 256, 0, stream>>>(
        K8, V8, sK, sV, schK, schV, Q, O, Swork, nullptr,
        n_kv, nq, np, 0, gqa, mask, mask_stride, n_kv_heads, mask_batch_stride);
}

int * page_nuse_scratch() {
    static int * p = nullptr;
    if (!p) {
        page_check(cudaMalloc(&p, 64 * sizeof(int)), "n_use scratch");
        page_check(cudaMemset(p, 0, 64 * sizeof(int)), "n_use scratch zero");
    }
    return p;
}

// First n>=64 write freezes z / s_ch per layer. The branch is on device memory so a
// CUDA graph captured on a later call still reads the values from the first write.
static constexpr int kFrLayers = 64;
static constexpr int kFrKv = 16;
__device__ int g_fr_flag[kFrLayers];
__device__ int g_fr_nkv[kFrLayers];
__device__ float g_fr_z[kFrLayers][kFrKv][256];
__device__ float g_fr_sk[kFrLayers][kFrKv][256];
__device__ float g_fr_sv[kFrLayers][kFrKv][256];

__device__ bool page_freeze_hit(int layer, int n_kv_heads) {
    return layer >= 0 && layer < kFrLayers && n_kv_heads > 0 && n_kv_heads <= kFrKv &&
           g_fr_flag[layer] && g_fr_nkv[layer] == n_kv_heads;
}

__global__ void page_freeze_reset(int layer, int n_kv_heads) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (layer < 0 || layer >= kFrLayers) return;
    if (g_fr_nkv[layer] != 0 && g_fr_nkv[layer] != n_kv_heads) {
        g_fr_flag[layer] = 0;
        g_fr_nkv[layer] = 0;
    }
}

__global__ void page_z_or_frozen(const float *Kh, float *z, int n, const int *n_lim, int n_kv_heads, int layer) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int kv = n_kv_heads > 0 ? h % n_kv_heads : 0;
    if (page_freeze_hit(layer, n_kv_heads)) {
        z[h * 256 + d] = g_fr_z[layer][kv][d];
        return;
    }
    int lim = page_row_lim(n, h, n_lim, n_kv_heads);
    const float *base = Kh + (size_t)h * n * 256;
    float s = 0.f;
    for (int t = 0; t < lim; ++t) s += base[(size_t)t * 256 + d];
    z[h * 256 + d] = lim > 0 ? s / (float)lim : 0.f;
}

__global__ void page_sch_or_frozen(const float *X, const float *z, float *sch, int n, int use_z,
                                   const int *n_lim, int n_kv_heads, int layer, int which) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int kv = n_kv_heads > 0 ? h % n_kv_heads : 0;
    if (page_freeze_hit(layer, n_kv_heads)) {
        sch[h * 256 + d] = (which ? g_fr_sv[layer][kv] : g_fr_sk[layer][kv])[d];
        return;
    }
    int lim = page_row_lim(n, h, n_lim, n_kv_heads);
    const float *base = X + (size_t)h * n * 256;
    float zd = (use_z && z) ? z[h * 256 + d] : 0.f;
    float a = 0.f;
    for (int t = 0; t < lim; ++t) a = fmaxf(a, fabsf(base[(size_t)t * 256 + d] - zd));
    a = fmaxf(a, 1e-6f);
    __shared__ float logs[256];
    logs[d] = logf(a);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (d < s) logs[d] += logs[d + s];
        __syncthreads();
    }
    float abar = expf(logs[0] * (1.f / 256.f));
    float sc = a / abar;
    if (sc < 0.125f) sc = 0.125f;
    if (sc > 8.f) sc = 8.f;
    sch[h * 256 + d] = sc;
}

__global__ void page_freeze_commit(int layer, int n_kv_heads, int n_batch, const int *n_use,
                                   const float *z, const float *sk, const float *sv) {
    if (layer < 0 || layer >= kFrLayers || n_kv_heads < 1 || n_kv_heads > kFrKv || n_batch != 1) return;
    if (g_fr_flag[layer]) return;
    int lim = n_use ? n_use[0] : 0;
    if (lim < 64) return;
    int kv = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    if (kv < n_kv_heads) {
        g_fr_z[layer][kv][d] = z[kv * 256 + d];
        g_fr_sk[layer][kv][d] = sk[kv * 256 + d];
        g_fr_sv[layer][kv][d] = sv[kv * 256 + d];
    }
}

__global__ void page_freeze_flag(int layer, int n_kv_heads, int n_batch, const int *n_use) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (layer < 0 || layer >= kFrLayers || n_kv_heads < 1 || n_kv_heads > kFrKv || n_batch != 1) return;
    if (g_fr_flag[layer]) return;
    int lim = n_use ? n_use[0] : 0;
    if (lim < 64) return;
    g_fr_nkv[layer] = n_kv_heads;
    g_fr_flag[layer] = 1;
}

}  // namespace

bool reex_sage_try_page_flash(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static int enabled = -1;
    if (enabled < 0) enabled = page_env_on("LLAMA_REEX_SAGE_PAGE");
    if (!enabled) return false;

    auto skip = [](const char *why) {
        static int n = 0;
        if (n < 4) {
            fprintf(stderr, "reex_sage_page: skip (%s)\n", why);
            ++n;
        }
        return false;
    };

    if (dst->op != GGML_OP_FLASH_ATTN_EXT) return skip("not flash attn");

    ggml_tensor *Q = dst->src[0];
    ggml_tensor *K = dst->src[1];
    ggml_tensor *V = dst->src[2];
    ggml_tensor *mask = dst->src[3];
    ggml_tensor *sinks = dst->src[4];
    if (!Q || !K || !V) return skip("missing qkv");
    if (sinks) return skip("attention sink");

    const int D = (int)Q->ne[0];
    const int n_tokens = (int)Q->ne[1];
    const int n_q_heads = (int)Q->ne[2];
    const int n_batch = (int)Q->ne[3];
    const int n_kv = (int)K->ne[1];
    const int n_kv_heads = (int)K->ne[2];
    if (D != 256 || (int)V->ne[0] != 256) return skip("head dim");
    if (n_tokens <= 0 || n_kv <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || n_batch <= 0) return skip("empty");
    if (n_q_heads % n_kv_heads != 0) return skip("gqa");
    if (n_batch * n_kv_heads > 65535) return skip("grid");
    if ((int)K->ne[0] != 256 || (int)K->ne[3] != n_batch) return skip("k shape");
    if ((int)V->ne[1] != n_kv || (int)V->ne[2] != n_kv_heads || (int)V->ne[3] != n_batch) return skip("v shape");

    float scale = 0.f, max_bias = 0.f, softcap = 0.f;
    memcpy(&scale, (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const char *)dst->op_params + sizeof(float), sizeof(float));
    memcpy(&softcap, (const char *)dst->op_params + 2 * sizeof(float), sizeof(float));
    if (max_bias != 0.f || softcap != 0.f) return skip("alibi or softcap");
    if (!(scale > 0.f)) return skip("scale");

    const int tq = qkv_type_code(Q->type);
    const int tk = qkv_type_code(K->type);
    const int tv = qkv_type_code(V->type);
    if (tq < 0 || tk < 0 || tv < 0) return skip("qkv type");
    if (dst->type != GGML_TYPE_F32) return skip("dst type");

    const __half *mask_ptr = nullptr;
    int mask_stride = 0;
    int mask_batch_stride = 0;
    if (mask) {
        if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) return skip("mask type");
        if ((int)mask->ne[0] != n_kv || (int)mask->ne[1] < n_tokens || (int)mask->ne[2] != 1) return skip("mask shape");
        if ((int)mask->ne[3] != 1 && (int)mask->ne[3] != n_batch) return skip("mask batch");
        mask_ptr = (const __half *)mask->data;
        mask_stride = (int)mask->ne[0];
        mask_batch_stride = ((int)mask->ne[3] == n_batch) ? (int)(mask->nb[3] / sizeof(__half)) : 0;
    }

    const int gqa = n_q_heads / n_kv_heads;
    const int heads = n_batch * n_kv_heads;
    const int nq = n_tokens * gqa;
    const int np = (n_kv + 63) / 64;
    // Graph scale is applied by stretching Q. The page kernel then multiplies by 1/sqrt(256).
    const float q_mul = scale / kAlpha;

    static int fullrow = -1;
    static int f32sp = -1;
    if (fullrow < 0) fullrow = page_env_on("LLAMA_REEX_SAGE_PAGE_FULLROW");
    if (f32sp < 0) {
        // Default is the FP32 scale. PAGE_F32SP still overrides when set; PAGE_FP16SP forces the floor.
        if (std::getenv("LLAMA_REEX_SAGE_PAGE_F32SP") && std::getenv("LLAMA_REEX_SAGE_PAGE_F32SP")[0]) {
            f32sp = page_env_on("LLAMA_REEX_SAGE_PAGE_F32SP");
        } else {
            f32sp = page_env_on("LLAMA_REEX_SAGE_PAGE_FP16SP") ? 0 : 1;
        }
    }

    static int row_sv = -1;
    static int p127 = -1;
    if (row_sv < 0) row_sv = page_env_on("LLAMA_REEX_SAGE_PAGE_VROW");
    if (p127 < 0) p127 = page_env_on("LLAMA_REEX_SAGE_PAGE_P127");

    static int logged = 0;
    if (!logged) {
        logged = 1;
        fprintf(stderr, "reex_sage_page: FLASH_ATTN_EXT DCIM page loop D=256 (%s, %s%s%s)\n",
                fullrow ? "full-row exp2" : "online softmax",
                f32sp ? "fp32 sP" : "fp16 sP",
                row_sv ? ", row sV" : "",
                p127 ? ", P8 0-127" : "");
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> Qc(ctx.pool(), (size_t)heads * nq * 256);
    ggml_cuda_pool_alloc<float> Kc(ctx.pool(), (size_t)heads * n_kv * 256);
    ggml_cuda_pool_alloc<float> Vc(ctx.pool(), (size_t)heads * n_kv * 256);
    ggml_cuda_pool_alloc<float> Kh(ctx.pool(), (size_t)heads * n_kv * 256);
    ggml_cuda_pool_alloc<float> Vh(ctx.pool(), (size_t)heads * n_kv * 256);
    ggml_cuda_pool_alloc<float> z(ctx.pool(), (size_t)heads * 256);
    ggml_cuda_pool_alloc<float> schK(ctx.pool(), (size_t)heads * 256);
    ggml_cuda_pool_alloc<float> schV(ctx.pool(), (size_t)heads * 256);
    ggml_cuda_pool_alloc<float> O(ctx.pool(), (size_t)heads * nq * 256);
    ggml_cuda_pool_alloc<int8_t> K8(ctx.pool());
    ggml_cuda_pool_alloc<int8_t> V8(ctx.pool());
    ggml_cuda_pool_alloc<__half> sK(ctx.pool());
    ggml_cuda_pool_alloc<__half> sV(ctx.pool());
    ggml_cuda_pool_alloc<float> Swork(ctx.pool());
    float *swork_ptr = nullptr;
    if (fullrow) {
        Swork.alloc((size_t)heads * (size_t)nq * (size_t)n_kv);
        swork_ptr = Swork.ptr;
    }

    auto launch_n = [](size_t n) -> int {
        size_t blocks = (n + 255) / 256;
        if (blocks < 1) blocks = 1;
        if (blocks > 2048) blocks = 2048;
        return (int)blocks;
    };

    page_gather_q<<<launch_n((size_t)heads * nq * 256), 256, 0, stream>>>(
        (const char *)Q->data, tq, Q->nb[0], Q->nb[1], Q->nb[2], Q->nb[3], n_tokens, gqa, n_kv_heads, n_batch, q_mul, Qc.ptr);
    page_gather_kv<<<launch_n((size_t)heads * n_kv * 256), 256, 0, stream>>>(
        (const char *)K->data, tk, K->nb[0], K->nb[1], K->nb[2], K->nb[3], n_kv, n_kv_heads, n_batch, Kc.ptr);
    page_gather_kv<<<launch_n((size_t)heads * n_kv * 256), 256, 0, stream>>>(
        (const char *)V->data, tv, V->nb[0], V->nb[1], V->nb[2], V->nb[3], n_kv, n_kv_heads, n_batch, Vc.ptr);
    round_bf16<<<launch_n((size_t)heads * nq * 256), 256, 0, stream>>>(Qc.ptr, heads * nq * 256);
    round_bf16<<<launch_n((size_t)heads * n_kv * 256), 256, 0, stream>>>(Kc.ptr, heads * n_kv * 256);
    round_bf16<<<launch_n((size_t)heads * n_kv * 256), 256, 0, stream>>>(Vc.ptr, heads * n_kv * 256);
    hadamard_k<<<dim3(n_kv, heads), 256, 0, stream>>>(Kc.ptr, Kh.ptr, n_kv);
    hadamard_v<<<dim3(n_kv, heads), 256, 0, stream>>>(Vc.ptr, Vh.ptr, n_kv);

    static int calib = -1;
    if (calib < 0) calib = page_env_default("LLAMA_REEX_SAGE_PAGE_CALIB", 0);
    // int32 slot 6. Slot 4 is n_kv_max. Slot 5 is the vision Sage marker.
    // 0 means the graph did not tag a layer.
    const int layer_tag = dst->op_params[6];
    const int layer = layer_tag > 0 ? layer_tag - 1 : -1;
    int *n_use_ptr = n_batch <= 64 ? page_nuse_scratch() : nullptr;
    if (n_use_ptr) {
        page_mask_nuse<<<n_batch, 256, 0, stream>>>(mask_ptr, n_kv, n_tokens, mask_stride, mask_batch_stride, n_use_ptr);
    }
    const int calib_src = g_page_calib.apply(layer, n_kv_heads, n_batch, n_kv, Kh.ptr, Vh.ptr, z.ptr, schK.ptr, schV.ptr, stream, n_use_ptr);
    if (calib_src == 1) {
        // offline file already copied into z / s_ch
    } else if (calib_src == 0 && calib) {
        static int freeze_logged = 0;
        if (!freeze_logged) {
            freeze_logged = 1;
            fprintf(stderr, "reex_sage_page: z/s_ch freeze on the first write with n>=64\n");
        }
        page_freeze_reset<<<1, 1, 0, stream>>>(layer, n_kv_heads);
        page_z_or_frozen<<<heads, 256, 0, stream>>>(Kh.ptr, z.ptr, n_kv, n_use_ptr, n_kv_heads, layer);
        page_sch_or_frozen<<<heads, 256, 0, stream>>>(Kh.ptr, z.ptr, schK.ptr, n_kv, 1, n_use_ptr, n_kv_heads, layer, 0);
        page_sch_or_frozen<<<heads, 256, 0, stream>>>(Vh.ptr, nullptr, schV.ptr, n_kv, 0, n_use_ptr, n_kv_heads, layer, 1);
        if (n_batch == 1 && n_kv_heads <= kFrKv) {
            page_freeze_commit<<<n_kv_heads, 256, 0, stream>>>(layer, n_kv_heads, n_batch, n_use_ptr, z.ptr, schK.ptr, schV.ptr);
            page_freeze_flag<<<1, 1, 0, stream>>>(layer, n_kv_heads, n_batch, n_use_ptr);
        }
    } else {
        fill_const<<<launch_n((size_t)heads * 256), 256, 0, stream>>>(z.ptr, heads * 256, 0.f);
        fill_const<<<launch_n((size_t)heads * 256), 256, 0, stream>>>(schK.ptr, heads * 256, 1.f);
        fill_const<<<launch_n((size_t)heads * 256), 256, 0, stream>>>(schV.ptr, heads * 256, 1.f);
    }

    // In-sample z changes with the current KV, so those codes cannot be appended.
    const bool frozen = !(calib_src == 0 && calib);
    const bool use_cache = frozen && layer >= 0 && layer < 64 && n_batch > 0 && n_batch <= PageKvSlot::kMaxBatch && n_use_ptr;
    int8_t *K8p = nullptr;
    int8_t *V8p = nullptr;
    __half *sKp = nullptr;
    __half *sVp = nullptr;
    int np_attn = np;
    if (use_cache) {
        PageKvSlot & slot = g_kv_cache[layer];
        slot.ensure(heads, n_kv, n_kv_heads, n_batch, stream);
        page_tok_hash<<<dim3((n_kv + 255) / 256, n_batch), 256, 0, stream>>>(
            Kh.ptr, Vh.ptr, slot.hash_cur, n_kv, n_kv_heads, slot.cap);
        page_cache_cut<<<n_batch, 256, 0, stream>>>(slot.hash_saved, slot.hash_cur, slot.n_stored, n_use_ptr, slot.cap);
        pack_kv<<<dim3(n_kv, heads), 256, 0, stream>>>(
            Kh.ptr, Vh.ptr, z.ptr, schK.ptr, schV.ptr, slot.K8, slot.V8, slot.sK, slot.sV,
            n_kv, slot.np, 0, slot.n_stored, n_kv_heads, row_sv, n_use_ptr);
        page_cache_store_hash<<<n_batch, 256, 0, stream>>>(slot.hash_saved, slot.hash_cur, slot.n_stored, n_use_ptr, slot.cap);
        K8p = slot.K8;
        V8p = slot.V8;
        sKp = slot.sK;
        sVp = slot.sV;
        np_attn = slot.np;
    } else {
        K8.alloc((size_t)heads * np * 4 * 64 * 64);
        V8.alloc((size_t)heads * np * 4 * 64 * 64);
        sK.alloc((size_t)heads * np * 4 * 64);
        sV.alloc((size_t)heads * np * 4 * 64);
        page_check(cudaMemsetAsync(K8.ptr, 0, (size_t)heads * np * 4 * 64 * 64, stream), "memset K");
        page_check(cudaMemsetAsync(V8.ptr, 0, (size_t)heads * np * 4 * 64 * 64, stream), "memset V");
        pack_kv<<<dim3(n_kv, heads), 256, 0, stream>>>(
            Kh.ptr, Vh.ptr, z.ptr, schK.ptr, schV.ptr, K8.ptr, V8.ptr, sK.ptr, sV.ptr,
            n_kv, np, 0, nullptr, n_kv_heads, row_sv, n_use_ptr);
        K8p = K8.ptr;
        V8p = V8.ptr;
        sKp = sK.ptr;
        sVp = sV.ptr;
    }

    auto launch = [&](auto kernel) {
        kernel(K8p, V8p, sKp, sVp, schK.ptr, schV.ptr, Qc.ptr, O.ptr, swork_ptr,
               n_kv, nq, np_attn, gqa, mask_ptr, mask_stride, n_kv_heads, mask_batch_stride, heads, stream);
    };
    if (!p127) {
        if (!fullrow && !f32sp) launch(page_launch_sage<1, 0, 255>);
        else if (!fullrow && f32sp) launch(page_launch_sage<1, 1, 255>);
        else if (fullrow && !f32sp) launch(page_launch_sage<0, 0, 255>);
        else launch(page_launch_sage<0, 1, 255>);
    } else {
        if (!fullrow && !f32sp) launch(page_launch_sage<1, 0, 127>);
        else if (!fullrow && f32sp) launch(page_launch_sage<1, 1, 127>);
        else if (fullrow && !f32sp) launch(page_launch_sage<0, 0, 127>);
        else launch(page_launch_sage<0, 1, 127>);
    }
    page_scatter<<<launch_n((size_t)heads * nq * 256), 256, 0, stream>>>(
        O.ptr, (char *)dst->data, dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3], n_tokens, gqa, n_kv_heads, n_batch);
    page_check(cudaGetLastError(), "launch");
    return true;
}
