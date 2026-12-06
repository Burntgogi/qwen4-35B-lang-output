// Real CUDA RTX 3090 GPU benchmark & correctness harness for qwen4_gpu_mask.cuh + qwen4_policy.hpp.
// Uses < 20 MiB VRAM (safe alongside live services!).
// Measures cudaEvent GPU kernel latency (us) for:
//   (1) L2-resident factored 1-bit mask + MTHR + sentinel guard (165 KiB VRAM)
//   (2) Legacy dense float bias addition baseline (248,320 * 4B per row)
//   (3) Naive DeviceToHost PCIe copy baseline
// And verifies 100% GPU suppression of observed leaked Han words (累计/上来/事项/恋爱) + Cyrillic А + MTHR + NaN/+inf/-inf sentinels!

#include "../native/qwen4_policy.hpp"
#include "../native/qwen4_gpu_mask.cuh"
#include "../native/qwen4_strata_bridge.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace qwen4::policy;
using namespace strata::kernels::q4lp_gpu;

__global__ void legacy_float_bias_add_kernel(float* __restrict__ logits, const float* __restrict__ bias, int n_vocab) {
    const int row = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float* l = logits + (size_t) row * n_vocab;
    for (int v = tid; v < n_vocab; v += stride) l[v] += bias[v];
}

__global__ void simple_greedy_kernel(const float* __restrict__ logits, int n_vocab, int* __restrict__ out) {
    const int row = blockIdx.x;
    const float* l = logits + (size_t) row * n_vocab;
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    for (int v = threadIdx.x; v < n_vocab; v += blockDim.x) {
        float val = l[v];
        if (val > bv) { bv = val; bi = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        int wi = lane < nw ? si[lane] : n_vocab;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out[row] = (wi < n_vocab) ? wi : 0;
    }
}

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU 0: %s (SM %d.%d, L2 %.1f MiB)\n", prop.name, prop.major, prop.minor, prop.l2CacheSize / (1024.0 * 1024.0));

    // Build realistic 248,320-token vocabulary containing exact observed Qwen4 tokens + Hangul + English + Cyrillic + EOS
    const uint32_t V = 248320;
    const uint32_t words32 = (V + 31u) >> 5;
    std::vector<uint32_t> offs(V + 1, 0);
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> types(V, 1);

    // Special named test token IDs matching real Qwen4 patterns:
    const uint32_t TID_LEIJI = 103840;   // 累计
    const uint32_t TID_SHANGLAI = 104466;// 上来
    const uint32_t TID_SHIXIANG = 98913; // 事项
    const uint32_t TID_LIANAI = 104667;  // 恋爱
    const uint32_t TID_CYRL_A = 140000;  // А (Cyrillic)
    const uint32_t TID_EN_TOTAL = 5000;  // total
    const uint32_t TID_KO_NU = 175000;   // 누
    const uint32_t TID_EN_HTTP = 6000;   // HTTP
    const uint32_t TID_EOS = 248046;

    bytes.reserve(V * 3);
    for (uint32_t t = 0; t < V; ++t) {
        const char* s = "a";
        if (t == TID_LEIJI) s = "\xe7\xb4\xaf\xe8\xae\xa1";          // 累计
        else if (t == TID_SHANGLAI) s = "\xe4\xb8\x8a\xe6\x9d\xa5";  // 上来
        else if (t == TID_SHIXIANG) s = "\xe4\xba\x8b\xe9\xa1\xb9";  // 事项
        else if (t == TID_LIANAI) s = "\xe6\x81\x8b\xe7\x88\xb1";    // 恋爱
        else if (t == TID_CYRL_A) s = "\xd0\x90";                    // А
        else if (t == TID_EN_TOTAL) s = "total";
        else if (t == TID_KO_NU) s = "\xeb\x88\x84";                 // 누
        else if (t == TID_EN_HTTP) s = "HTTP";
        else if (t == TID_EOS) { s = "<|im_end|>"; types[t] = 3; }
        else if (t >= 248044) { s = ""; types[t] = 5; }
        else if (t >= 95000 && t < 130000) s = "\xe6\xbc\xa2";       // ~35k Han tokens
        else if (t >= 170000 && t < 190000) s = "\xed\x95\x9c";      // ~20k Hangul tokens
        size_t n = std::strlen(s);
        bytes.insert(bytes.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + n);
        offs[t + 1] = uint32_t(bytes.size());
    }
    uint32_t eos[] = {TID_EOS};

    // Korean cp_class: allow ASCII printable, Hangul AC00..D7A3; forbid Han & Cyrillic
    std::vector<uint8_t> cp_cls(0x110000, CP_FORBIDDEN);
    for (uint32_t cp = 0x20; cp < 0x7F; ++cp) cp_cls[cp] = CP_BASE_GENERAL;
    for (uint32_t cp = 0xAC00; cp <= 0xD7A3; ++cp) cp_cls[cp] = CP_BASE_GENERAL;

    CompiledPolicy pol = CompiledPolicy::compile(
        ByteDfa::build(cp_cls.data(), 2), V, offs.data(), bytes.data(), types.data(), eos, 1);

    std::vector<uint64_t> h_mask64(pol.bit_words);
    pol.fill_valid_bitset(0, 10, h_mask64.data());
    std::vector<uint32_t> h_mask32(words32 * 4);
    for (int r = 0; r < 4; ++r)
        std::memcpy(h_mask32.data() + r * words32, h_mask64.data(), words32 * 4);
    std::vector<uint32_t> h_tbits32(words32);
    std::memcpy(h_tbits32.data(), pol.target_script_bits.data(), words32 * 4);

    // Allocate tiny GPU buffers (< 10 MiB total!)
    float *d_logits = nullptr, *d_logits_orig = nullptr, *d_legacy_bias = nullptr;
    uint32_t *d_masks = nullptr, *d_tbits = nullptr;
    int *d_stats = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_logits, 4 * size_t(V) * sizeof(float)));
    CK(cudaMalloc(&d_logits_orig, 4 * size_t(V) * sizeof(float)));
    CK(cudaMalloc(&d_legacy_bias, size_t(V) * sizeof(float)));
    CK(cudaMalloc(&d_masks, 4 * size_t(words32) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_tbits, size_t(words32) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_stats, 64 * sizeof(int)));
    CK(cudaMalloc(&d_out, 16 * sizeof(int)));

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_logits(4 * size_t(V));
    for (auto& x : h_logits) x = nd(rng);
    std::vector<float> h_legacy_bias(V, 0.0f);
    for (uint32_t v = 0; v < V; ++v)
        if (!((h_mask32[v >> 5] >> (v & 31)) & 1u)) h_legacy_bias[v] = -std::numeric_limits<float>::infinity();

    CK(cudaMemcpy(d_logits_orig, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_legacy_bias, h_legacy_bias.data(), V * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_masks, h_mask32.data(), h_mask32.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tbits, h_tbits32.data(), h_tbits32.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // ---- PART 1: REAL RTX 3090 FUNCTIONAL CORRECTNESS PROOFS ----
    auto run_one_gpu_case = [&](const std::vector<float>& row_l, float mthr_delta) -> int {
        CK(cudaMemcpy(d_logits, row_l.data(), V * sizeof(float), cudaMemcpyHostToDevice));
        int h_init[64];
        int ninf_ord = (int)(0xff800000u ^ 0x7fffffffu);
        for (int i = 0; i < 16; ++i) { h_init[i] = 0; h_init[16 + i] = 0; h_init[32 + i] = ninf_ord; h_init[48 + i] = ninf_ord; }
        CK(cudaMemcpy(d_stats, h_init, sizeof(h_init), cudaMemcpyHostToDevice));
        q4lp_mask_and_stats_kernel<<<dim3(61, 1), 256>>>(d_logits, V, words32, d_masks, d_stats, d_stats + 16, d_stats + 32, d_stats + 48);
        if (mthr_delta > 0.0f)
            q4lp_mthr_boost_kernel<<<dim3(61, 1), 256>>>(d_logits, V, words32, d_masks, d_tbits, d_stats + 32, d_stats + 48, mthr_delta);
        simple_greedy_kernel<<<1, 1024>>>(d_logits, V, d_out);
        q4lp_sentinel_guard_kernel<<<1, 32>>>(d_out, 1, d_stats, d_stats + 16);
        int picked = -99;
        CK(cudaMemcpy(&picked, d_out, sizeof(int), cudaMemcpyDeviceToHost));
        return picked;
    };

    // Case 1: Observed 4 Han words (累计/上来/事项/恋爱) + Cyrillic А spike to +100, English 'total'=+4.2, Korean '누'=+3.5
    std::vector<float> l1(V, -20.0f);
    l1[TID_LEIJI] = 100.0f; l1[TID_SHANGLAI] = 95.0f; l1[TID_SHIXIANG] = 90.0f; l1[TID_LIANAI] = 85.0f; l1[TID_CYRL_A] = 80.0f;
    l1[TID_EN_TOTAL] = 4.2f; l1[TID_KO_NU] = 3.5f;
    int p_hard = run_one_gpu_case(l1, 0.0f);
    int p_mthr = run_one_gpu_case(l1, 2.0f);
    if (p_hard != int(TID_EN_TOTAL) || p_mthr != int(TID_KO_NU)) {
        std::fprintf(stderr, "GPU FAIL Case 1: hard=%d (exp %u), mthr=%d (exp %u)\n", p_hard, TID_EN_TOTAL, p_mthr, TID_KO_NU);
        return 1;
    }

    // Case 2: Genuine English 'HTTP'=+11.0, Korean '누'=+10.5, Han '累计'=+2.0 -> MTHR must NOT fire (0 perturbation!)
    std::vector<float> l2(V, -20.0f);
    l2[TID_EN_HTTP] = 11.0f; l2[TID_KO_NU] = 10.5f; l2[TID_LEIJI] = 2.0f;
    if (run_one_gpu_case(l2, 2.0f) != int(TID_EN_HTTP)) {
        std::fprintf(stderr, "GPU FAIL Case 2: MTHR perturbed genuine HTTP!\n");
        return 1;
    }

    // Case 3: Empty support (-inf) -> -1; NaN on valid token -> -2; +inf on valid token -> -2! (NEVER token 0!)
    std::vector<float> l_empty(V, -std::numeric_limits<float>::infinity());
    l_empty[TID_LEIJI] = 50.0f;
    if (run_one_gpu_case(l_empty, 2.0f) != -1) { std::fprintf(stderr, "GPU FAIL Case 3a: empty != -1\n"); return 1; }
    std::vector<float> l_nan(V, 0.0f); l_nan[TID_EN_HTTP] = std::numeric_limits<float>::quiet_NaN();
    if (run_one_gpu_case(l_nan, 2.0f) != -2) { std::fprintf(stderr, "GPU FAIL Case 3b: NaN != -2\n"); return 1; }
    std::vector<float> l_pinf(V, 0.0f); l_pinf[TID_EN_HTTP] = std::numeric_limits<float>::infinity();
    if (run_one_gpu_case(l_pinf, 2.0f) != -2) { std::fprintf(stderr, "GPU FAIL Case 3c: +inf != -2\n"); return 1; }

    // ---- PART 2: REAL RTX 3090 GPU KERNEL MICROBENCHMARK (cudaEvent) ----
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    int h_init[64];
    int ninf_ord = (int)(0xff800000u ^ 0x7fffffffu);
    for (int i = 0; i < 16; ++i) { h_init[i] = 0; h_init[16 + i] = 0; h_init[32 + i] = ninf_ord; h_init[48 + i] = ninf_ord; }
    CK(cudaMemcpy(d_stats, h_init, sizeof(h_init), cudaMemcpyHostToDevice));

    const int ITERS = 500;
    for (int T : {1, 4}) {
        // Warmup
        for (int i = 0; i < 20; ++i) {
            q4lp_mask_and_stats_kernel<<<dim3(61, T), 256>>>(d_logits, V, words32, d_masks, d_stats, d_stats + 16, d_stats + 32, d_stats + 48);
            q4lp_mthr_boost_kernel<<<dim3(61, T), 256>>>(d_logits, V, words32, d_masks, d_tbits, d_stats + 32, d_stats + 48, 2.0f);
            q4lp_sentinel_guard_kernel<<<1, 32>>>(d_out, T, d_stats, d_stats + 16);
        }
        CK(cudaDeviceSynchronize());

        // Measure new L2-resident float4 bitset (1 kernel, no-MTHR path)
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < ITERS; ++i) {
            q4lp_mask_and_stats_kernel<<<dim3(61, T), 256>>>(d_logits, V, words32, d_masks, d_stats, d_stats + 16, d_stats + 32, d_stats + 48);
        }
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms_mask_only = 0; CK(cudaEventElapsedTime(&ms_mask_only, ev0, ev1));

        // Measure new L2-resident factored bitset + sparse MTHR + sentinel kernels
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < ITERS; ++i) {
            q4lp_mask_and_stats_kernel<<<dim3(61, T), 256>>>(d_logits, V, words32, d_masks, d_stats, d_stats + 16, d_stats + 32, d_stats + 48);
            q4lp_mthr_boost_kernel<<<dim3(32, T), 256>>>(d_logits, V, words32, d_masks, d_tbits, d_stats + 32, d_stats + 48, 2.0f);
            q4lp_sentinel_guard_kernel<<<1, 32>>>(d_out, T, d_stats, d_stats + 16);
        }
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms_new = 0; CK(cudaEventElapsedTime(&ms_new, ev0, ev1));

        // Measure legacy dense float bias add kernel (warm 1-row bias)
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < ITERS; ++i)
            legacy_float_bias_add_kernel<<<dim3(61, T), 256>>>(d_logits, d_legacy_bias, V);
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms_leg = 0; CK(cudaEventElapsedTime(&ms_leg, ev0, ev1));

        // Measure naive D2H copy baseline (copying T*V floats to host)
        std::vector<float> h_tmp(size_t(T) * V);
        CK(cudaEventRecord(ev0));
        for (int i = 0; i < 50; ++i)
            CK(cudaMemcpy(h_tmp.data(), d_logits, size_t(T) * V * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms_d2h = 0; CK(cudaEventElapsedTime(&ms_d2h, ev0, ev1));

        float us_mask = (ms_mask_only * 1000.0f) / ITERS;
        float us_new = (ms_new * 1000.0f) / ITERS;
        float us_leg = (ms_leg * 1000.0f) / ITERS;
        float us_d2h = (ms_d2h * 1000.0f) / 50.0f;
        std::printf("T=%d (V=%u) | Bitset-float4: %5.2f us (%.2fx vs Legacy) | Bitset+MTHR+Guard: %5.2f us | Legacy FloatBias: %5.2f us | D2H: %6.2f us (%.1fx vs D2H)\n",
                    T, V, us_mask, us_leg / us_mask, us_new, us_leg, us_d2h, us_d2h / us_new);
    }
    std::printf("PASS: Real RTX 3090 GPU verification (累计/上来/事项/恋爱 blocked, MTHR rescued 누, HTTP untouched, NaN/+inf=-2, empty=-1)\n");
    return 0;
}
