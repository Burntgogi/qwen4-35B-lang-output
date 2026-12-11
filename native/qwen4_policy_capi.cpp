#include "qwen4_policy.hpp"
#include <utility>

#if defined(_WIN32)
#define Q4LP_API extern "C" __declspec(dllexport)
#else
#define Q4LP_API extern "C" __attribute__((visibility("default")))
#endif

using namespace qwen4::policy;
struct PolicyHandle { CompiledPolicy pol; };
static inline const CompiledPolicy* P(const void* h) noexcept { return h ? &static_cast<const PolicyHandle*>(h)->pol : nullptr; }

Q4LP_API void* q4lp_compile(const uint8_t* cp_class, uint16_t nr, uint32_t V, const uint32_t* offs,
                            const uint8_t* bytes, const uint8_t* types, const uint32_t* eos, uint32_t eos_n) {
    try { return new PolicyHandle{CompiledPolicy::compile(ByteDfa::build(cp_class, nr), V, offs, bytes, types, eos, eos_n)}; }
    catch (...) { return nullptr; }
}
Q4LP_API void* q4lp_deserialize(const uint8_t* data, uint64_t len) {
    if (len > MAX_Q4LP_BLOB_BYTES) return nullptr;
    try {
        auto policy = CompiledPolicy::deserialize(data, static_cast<size_t>(len));
        return new PolicyHandle{std::move(policy)};
    }
    catch (...) { return nullptr; }
}
Q4LP_API void q4lp_free(void* h) { delete static_cast<PolicyHandle*>(h); }

Q4LP_API void q4lp_stats(const void* h, uint32_t* v, uint16_t* r, uint16_t* s, uint16_t* md,
                         uint32_t* ct, uint32_t* rpe, uint32_t* me, uint64_t* rb, uint64_t* tb) {
    const auto* p = P(h); if (!p) return;
    if (v) *v = p->vocab_size; if (r) *r = p->dfa.num_roots; if (s) *s = p->dfa.num_states;
    if (md) *md = p->max_closing_dist; if (ct) *ct = p->cont_token_count;
    if (rpe) *rpe = uint32_t(p->root_partial_edges.size()); if (me) *me = uint32_t(p->mid_edges.size());
    if (rb) *rb = uint64_t(p->factored_mask_bytes()); if (tb) *tb = uint64_t(p->total_resident_bytes());
}

Q4LP_API uint16_t q4lp_step_bytes(const void* h, uint16_t st, const uint8_t* d, uint32_t n) {
    const auto* p = P(h); return (p && (!n || d)) ? p->dfa.step_bytes(st, d, n) : INVALID_STATE;
}
Q4LP_API uint16_t q4lp_advance_token(const void* h, uint16_t st, uint32_t t) {
    const auto* p = P(h); return p ? p->advance_token(st, t) : INVALID_STATE;
}
Q4LP_API uint16_t q4lp_closing_distance(const void* h, uint16_t st) {
    const auto* p = P(h); return (p && st < p->closing_distance.size()) ? p->closing_distance[st] : DIST_INF;
}
Q4LP_API int32_t q4lp_is_allowed(const void* h, uint16_t st, uint32_t t, uint32_t rem) {
    const auto* p = P(h); return (p && p->is_allowed(st, t, rem)) ? 1 : 0;
}
Q4LP_API void q4lp_fill_valid_bitset(const void* h, uint16_t st, uint32_t rem, uint64_t* out) {
    const auto* p = P(h); if (p && out) p->fill_valid_bitset(st, rem, out);
}
Q4LP_API int32_t q4lp_sample_greedy(const void* h, const float* l, uint16_t st, uint32_t rem, int32_t* out) {
    const auto* p = P(h); return p ? p->sample_greedy(l, st, rem, out) : STATUS_INVALID_STATE;
}
Q4LP_API int32_t q4lp_sample_greedy_scalar(const void* h, const float* l, uint16_t st, uint32_t rem, int32_t* out) {
    const auto* p = P(h); return p ? p->sample_greedy_scalar(l, st, rem, out) : STATUS_INVALID_STATE;
}
Q4LP_API int32_t q4lp_sample_greedy_mthr(const void* h, const float* l, uint16_t st, uint32_t rem,
                                         float mthr_delta, int32_t* out, int32_t* triggered) {
    const auto* p = P(h); return p ? p->sample_greedy_mthr(l, st, rem, mthr_delta, out, triggered) : STATUS_INVALID_STATE;
}
Q4LP_API int32_t q4lp_speculative_verify_prob(const void* h, uint16_t st, uint32_t rem, const float* tl, const float* dp,
                                              uint32_t dt, double ua, double ur, int32_t* oa, int32_t* ot) {
    const auto* p = P(h);
    if (!p) return STATUS_INVALID_STATE;
    try { return p->speculative_verify_prob(st, rem, tl, dp, dt, ua, ur, oa, ot); }
    catch (...) { return STATUS_INVALID_STATE; }
}
Q4LP_API int32_t q4lp_commit_tokens(const void* h, uint16_t* st, const int32_t* c, int32_t n, uint32_t rem, int64_t* part) {
    const auto* p = P(h);
    return (p && st && part) ? p->commit_tokens(*st, c, n, rem, *part) : STATUS_INVALID_STATE;
}
Q4LP_API uint64_t q4lp_serialize(const void* h, uint8_t** out_buf) {
    const auto* p = P(h);
    if (!p || !out_buf) return 0;
    try {
        auto b = p->serialize();
        auto* raw = new uint8_t[b.size()];
        std::memcpy(raw, b.data(), b.size());
        *out_buf = raw;
        return b.size();
    } catch (...) { return 0; }
}
Q4LP_API void q4lp_free_buf(uint8_t* buf) { delete[] buf; }

Q4LP_API uint64_t q4lp_verify_exhaustive_equivalence(const void* h, uint32_t max_budget) {
    const auto* p = P(h);
    if (!p || max_budget > 1024u) return UINT64_MAX;
    uint64_t err = 0;
    std::vector<uint64_t> bits(p->bit_words);
    for (uint16_t st = 0; st < p->dfa.num_states; ++st) {
        if (p->closing_distance[st] == DIST_INF) continue;
        for (uint64_t rem = 0; rem <= uint64_t(max_budget); ++rem) {
            p->fill_valid_bitset(st, uint32_t(rem), bits.data());
            for (uint32_t t = 0; t < p->vocab_size; ++t) {
                bool fast = ((bits[t >> 6] >> (t & 63u)) & 1ULL) != 0;
                uint16_t nxt = p->advance_token(st, t);
                err += (fast != (nxt != INVALID_STATE && p->closing_distance[nxt] <= rem));
            }
        }
    }
    return err;
}

Q4LP_API uint64_t q4lp_verify_all_codepoints(const void* h, const uint8_t* cp_class) {
    const auto* p = P(h); if (!p || !cp_class) return UINT64_MAX;
    const auto& d = p->dfa;
    uint64_t err = 0;
    for (uint32_t cp = 0; cp < 0x110000u; ++cp) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) continue;
        uint8_t utf8[4]; size_t n = 0;
        if (cp < 0x80u) { utf8[0] = uint8_t(cp); n = 1; }
        else if (cp < 0x800u) { utf8[0] = uint8_t(0xC0u | (cp >> 6)); utf8[1] = uint8_t(0x80u | (cp & 0x3Fu)); n = 2; }
        else if (cp < 0x10000u) { utf8[0] = uint8_t(0xE0u | (cp >> 12)); utf8[1] = uint8_t(0x80u | ((cp >> 6) & 0x3Fu)); utf8[2] = uint8_t(0x80u | (cp & 0x3Fu)); n = 3; }
        else { utf8[0] = uint8_t(0xF0u | (cp >> 18)); utf8[1] = uint8_t(0x80u | ((cp >> 12) & 0x3Fu)); utf8[2] = uint8_t(0x80u | ((cp >> 6) & 0x3Fu)); utf8[3] = uint8_t(0x80u | (cp & 0x3Fu)); n = 4; }
        for (uint16_t r = 0; r < d.num_roots; ++r) {
            uint16_t exp = cp_class[cp] ? ByteDfa::target_root(r, cp_class[cp], d.num_roots) : INVALID_STATE;
            err += (d.step_bytes(r, utf8, n) != exp);
        }
    }
    return err;
}
