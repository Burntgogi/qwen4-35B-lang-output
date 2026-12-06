// Deterministic C++20 Strata 0.1.75.1 pipeline harness:
// Proves post-sampling STRATA_FOLLOW forced substitution is rejected by commit_barrier
// BEFORE KV advancement (kv_len unchanged) AND BEFORE visible stdout emission (emitted == 0).
#include "../native/qwen4_strata_bridge.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace qwen4::policy;
using namespace qwen4::strata_bridge;

static int fail(const char* msg) {
    std::fprintf(stderr, "HARNESS FAIL: %s\n", msg);
    return 1;
}

int main() {
    // Mini vocabulary: 0='a', 1='한'(ed 95 9c), 2='三'(e4 b8 89 - Han), 3='А'(d0 90 - Cyrl), 4=EOS
    std::vector<std::string> toks = {"a", "\xed\x95\x9c", "\xe4\xb8\x89", "\xd0\x90", "<|im_end|>"};
    std::vector<uint32_t> offs = {0};
    std::vector<uint8_t> bytes;
    for (const auto& s : toks) {
        bytes.insert(bytes.end(), s.begin(), s.end());
        offs.push_back(uint32_t(bytes.size()));
    }
    std::vector<uint8_t> types = {1, 1, 1, 1, 3};
    uint32_t eos[] = {4};

    // Build Korean-like cp_class: allow ASCII 'a', Hangul '한' (U+D55C); forbid Han '三' & Cyrl 'А'
    std::vector<uint8_t> cp_cls(0x110000, CP_FORBIDDEN);
    cp_cls['a'] = CP_BASE_GENERAL;
    cp_cls[0xD55C] = CP_BASE_GENERAL;

    CompiledPolicy orig = CompiledPolicy::compile(
        ByteDfa::build(cp_cls.data(), 2), 5, offs.data(), bytes.data(), types.data(), eos, 1);

    // 1. Round-trip serialize -> deserialize + checksum tamper test
    auto blob = orig.serialize();
    CompiledPolicy pol = CompiledPolicy::deserialize(blob.data(), blob.size());
    auto tampered = blob;
    tampered[20] ^= 0xFFu;
    bool caught_tamper = false;
    try { (void) CompiledPolicy::deserialize(tampered.data(), tampered.size()); }
    catch (...) { caught_tamper = true; }
    if (!caught_tamper) return fail("corrupted blob checksum not rejected");

    // Simulated Strata pipeline2 state: KV length + stdout output buffer
    int64_t kv_len = 10;
    std::vector<int32_t> stdout_emitted;
    uint16_t state = 0;
    int64_t partials = 0;

    auto run_pipeline_step = [&](const float* logits, int32_t forced_follow_tok, int64_t produced_n, int64_t max_new) -> Status {
        int32_t draft[1] = {0};
        ActiveWindow win = preview_window(pol, state, draft, 1, false, produced_n, max_new);
        WindowScope scope(&win);
        int32_t outp[1] = {-99};
        Status s_sample = mask_and_sample_greedy_window(*active_window, logits, 1, outp);
        if (s_sample != STATUS_OK) return s_sample;
        // Simulate STRATA_FOLLOW mutating outp[0] AFTER sampling!
        if (forced_follow_tok >= 0) outp[0] = forced_follow_tok;
        // Commit barrier MUST run AFTER STRATA_FOLLOW and BEFORE pl_commit_async (KV) / stdout!
        Status s_bar = commit_barrier(pol, state, outp, 1, produced_n, max_new, partials);
        if (s_bar != STATUS_OK) return s_bar;
        // Only reached on STATUS_OK: advance KV & emit to stdout!
        kv_len += 1;
        stdout_emitted.push_back(outp[0]);
        return STATUS_OK;
    };

    // Case A: Logits strongly prefer forbidden Han '三' (100.0) & Cyrl 'А' (90.0); sampler must pick '한' (5.0)
    float logits_a[5] = {1.0f, 5.0f, 100.0f, 90.0f, 0.0f};
    if (run_pipeline_step(logits_a, -1, 0, 8) != STATUS_OK) return fail("valid masked step failed");
    if (kv_len != 11 || stdout_emitted.size() != 1 || stdout_emitted[0] != 1)
        return fail("valid step did not commit '한'");

    // Case B (Astra's #1 required test): STRATA_FOLLOW forces Han '三' (tok=2) AFTER sampling!
    // Must reject BEFORE KV advance (kv_len stays 11) AND BEFORE stdout emission (size stays 1)!
    Status sb = run_pipeline_step(logits_a, /*forced_follow_tok=*/2, 1, 8);
    if (sb != STATUS_REJECTED_COMMIT) return fail("STRATA_FOLLOW Han override was not rejected");
    if (kv_len != 11 || stdout_emitted.size() != 1)
        return fail("KV or stdout advanced after STRATA_FOLLOW Han rejection");

    // Case C: STRATA_FOLLOW forces Cyrillic 'А' (tok=3) AFTER sampling -> rejected before KV/stdout!
    Status sc = run_pipeline_step(logits_a, /*forced_follow_tok=*/3, 1, 8);
    if (sc != STATUS_REJECTED_COMMIT || kv_len != 11 || stdout_emitted.size() != 1)
        return fail("STRATA_FOLLOW Cyrillic override leaked into KV/stdout");

    // Case D: Empty support (-inf) & NaN logits -> rejected before KV/stdout, NEVER emits token 0!
    float logits_empty[5] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                             10.0f, 10.0f, -std::numeric_limits<float>::infinity()};
    if (run_pipeline_step(logits_empty, -1, 1, 8) != STATUS_EMPTY_SUPPORT || kv_len != 11 || stdout_emitted.size() != 1)
        return fail("empty support did not fail cleanly");

    float logits_nan[5] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f, 0.0f, 0.0f};
    if (run_pipeline_step(logits_nan, -1, 1, 8) != STATUS_NON_FINITE || kv_len != 11 || stdout_emitted.size() != 1)
        return fail("NaN logits did not fail cleanly");

    // Case E: Trailing forbidden token after EOS [EOS, Han] -> rejected!
    int32_t eos_trailing[2] = {4, 2};
    if (commit_barrier(pol, state, eos_trailing, 2, 1, 8, partials) != STATUS_REJECTED_COMMIT)
        return fail("trailing token after EOS was accepted");

    std::printf("PASS: cpp_strata_barrier_harness (serialize/deserialize, STRATA_FOLLOW reject pre-KV/stdout, NaN/empty, EOS suffix)\n");
    return 0;
}
